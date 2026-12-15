//! Non-destructive rule-based [`Tokenizer`] engine with `explain()`, streaming `pipe()`,
//! two-pass special-case matching, thread-safe `RwLock` caching, and `exclude`-based
//! MessagePack serialization (`DQ-63`~`DQ-69`).

pub mod matcher;
pub mod rules;
mod serialize;

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use spacy_core::strings::get_string_id;
use spacy_core::tokens::doc::Doc;
use spacy_core::typedefs::HashId;
use spacy_core::util::ensure_path;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::map::PreshMap;

use crate::diag::{emit_debug, emit_trace};

pub use matcher::{FindIterMatcher, SearchMatcher};
pub use rules::SpecialCaseToken;
use rules::validate_special_case;

// DD:DQ-66 — Separate Tokenizer rule external mutability (&mut self) from RwLock-guarded chunk cache without nested locks.
// DD:DQ-67 — Implement lossless non-destructive segmentation, whitespace rules, and two-pass special-case matching.
// DD:DQ-68 — Bypass cache in explain() while sharing Pass 1/Pass 2 rule evaluation with tokenize().
// DD:DQ-69 — Expose exclude-filtered MessagePack to_bytes/from_bytes and single-file to_disk/from_disk.
// DD:DQ-230 — Define object-safe DocTokenizer: Send + Sync trait with batching, explain error default, exclude serialization, and downcast.

/// Object-safe tokenizer interface implemented by the built-in [`Tokenizer`] and
/// custom or external-engine tokenizer adapters (`DQ-230`).
///
/// Inference methods borrow `&self` and require `Send + Sync` so pipelines can be shared
/// across threads without top-level locks.
pub trait DocTokenizer: Send + Sync {
    /// Tokenize `text` into a [`Doc`].
    fn tokenize(&self, text: &str) -> Result<Doc>;

    /// Tokenize a batch of texts into [`Doc`] instances preserving input order.
    ///
    /// Defaults to invoking [`DocTokenizer::tokenize`] sequentially.
    fn tokenize_batch(&self, texts: &[&str]) -> Result<Vec<Doc>> {
        let mut docs = Vec::with_capacity(texts.len());
        for &text in texts {
            docs.push(self.tokenize(text)?);
        }
        Ok(docs)
    }

    /// Explain rule-based tokenization decisions for `text`.
    ///
    /// Returns [`SpacyError::InvalidInput`] by default so non-rule-based tokenizers
    /// fail explicitly rather than silently returning an empty list.
    fn explain(&self, _text: &str) -> Result<Vec<(String, String)>> {
        Err(SpacyError::InvalidInput(String::from(
            "this DocTokenizer implementation does not support rule-based explain()",
        )))
    }

    /// Return `true` if this tokenizer supports binary and disk state serialization.
    fn is_serializable(&self) -> bool {
        false
    }

    /// Serialize tokenizer state into an `exclude`-filtered byte payload.
    ///
    /// Returns [`SpacyError::Serialization`] by default for non-serializable tokenizers.
    fn to_bytes(&self, _exclude: &[&str]) -> Result<Vec<u8>> {
        Err(SpacyError::Serialization {
            format: "msgpack",
            message: String::from("this DocTokenizer implementation is not serializable"),
        })
    }

    /// Restore tokenizer state from bytes produced by [`DocTokenizer::to_bytes`].
    ///
    /// Returns [`SpacyError::Serialization`] by default for non-serializable tokenizers.
    // Preserves spaCy's in-place deserialization API convention (F-1, DQ-230).
    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, _data: &[u8], _exclude: &[&str]) -> Result<()> {
        Err(SpacyError::Serialization {
            format: "msgpack",
            message: String::from("this DocTokenizer implementation is not serializable"),
        })
    }

    /// Persist tokenizer state to a single file at `path`.
    ///
    /// Returns [`SpacyError::Serialization`] when [`DocTokenizer::is_serializable`] is `false`.
    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("this DocTokenizer implementation is not serializable"),
            });
        }
        let dest = ensure_path(path);
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        let bytes = self.to_bytes(exclude)?;
        fs::write(&dest, bytes)?;
        Ok(())
    }

    /// Load tokenizer state from a single file at `path`.
    ///
    /// Returns [`SpacyError::Serialization`] when [`DocTokenizer::is_serializable`] is `false`.
    // Preserves spaCy's in-place deserialization API convention (F-1, DQ-230).
    #[allow(clippy::wrong_self_convention)]
    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        if !self.is_serializable() {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("this DocTokenizer implementation is not serializable"),
            });
        }
        let src = ensure_path(path);
        let bytes = fs::read(&src)?;
        self.from_bytes(&bytes, exclude)
    }

    /// Return this tokenizer as `&dyn Any` for type-safe downcasting.
    fn as_any(&self) -> &dyn Any;

    /// Return this tokenizer as `&mut dyn Any` for mutable type-safe downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Default maximum number of cached chunks in [`Tokenizer`], matching Python spaCy's `max_cache_size = 10000`.
pub const DEFAULT_MAX_CACHE_SIZE: usize = 10_000;

/// Maximum permitted input character length (`2^30`), matching Python spaCy `Errors.E025`.
const MAX_INPUT_CHAR_LEN: usize = 1 << 30;

#[derive(Debug, Clone)]
struct CachedTokens {
    words: Vec<String>,
}

#[derive(Debug, Clone)]
struct PendingToken {
    text: String,
    space: bool,
    norm: Option<String>,
}

#[derive(Debug, Clone)]
struct ExplainedToken {
    label: String,
    text: String,
    byte_start: usize,
    byte_end: usize,
}

#[derive(Debug, Clone, Default)]
struct SpecialTrieNode {
    children: BTreeMap<HashId, SpecialTrieNode>,
    keys: Vec<String>,
}

/// Lightweight Layer 4 internal `ORTH`-hash sequence trie implementing spaCy's Pass 2
/// `_special_matcher` without depending on Layer 5 `PhraseMatcher`.
#[derive(Debug, Clone, Default)]
struct SpecialCaseTrie {
    root: SpecialTrieNode,
    pattern_count: usize,
}

impl SpecialCaseTrie {
    const fn is_empty(&self) -> bool {
        self.pattern_count == 0
    }

    fn insert(&mut self, orth_ids: &[HashId], key: String) {
        if orth_ids.is_empty() {
            return;
        }
        let mut node = &mut self.root;
        for &id in orth_ids {
            node = node.children.entry(id).or_default();
        }
        if !node.keys.contains(&key) {
            node.keys.push(key);
            self.pattern_count += 1;
        }
    }

    fn find_matches(&self, orth_ids: &[HashId]) -> Vec<(usize, usize, &str)> {
        let mut matches = Vec::new();
        for start in 0..orth_ids.len() {
            let mut node = &self.root;
            for (offset, &id) in orth_ids[start..].iter().enumerate() {
                let Some(next) = node.children.get(&id) else {
                    break;
                };
                node = next;
                let end = start + offset + 1;
                for key in &node.keys {
                    matches.push((start, end, key.as_str()));
                }
            }
        }
        matches
    }
}

#[derive(Debug, Clone)]
struct CandidateSpan {
    start: usize,
    end: usize,
    key: String,
}

/// Select longest-first, leftmost-first non-overlapping spans, then sort ascending by `start`.
fn filter_special_spans(mut candidates: Vec<CandidateSpan>, len: usize) -> Vec<CandidateSpan> {
    candidates.sort_by(|a, b| {
        let len_a = a.end - a.start;
        let len_b = b.end - b.start;
        len_b
            .cmp(&len_a)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.key.cmp(&b.key))
    });

    let mut seen = vec![false; len];
    let mut accepted = Vec::new();
    for cand in candidates {
        if !(cand.start..cand.end).any(|idx| seen[idx]) {
            for slot in &mut seen[cand.start..cand.end] {
                *slot = true;
            }
            accepted.push(cand);
        }
    }

    accepted.sort_by_key(|c| c.start);
    accepted
}

/// Non-destructive, thread-safe spaCy tokenizer.
///
/// Rules and matchers are mutated through `&mut self` (automatically invalidating the internal
/// cache), while [`Tokenizer::tokenize`], [`Tokenizer::pipe`], and [`Tokenizer::explain`] take
/// `&self` and satisfy `Send + Sync`.
#[derive(Debug)]
pub struct Tokenizer {
    vocab: Arc<Vocab>,
    rules: BTreeMap<String, Vec<SpecialCaseToken>>,
    specials_by_hash: PreshMap<Vec<SpecialCaseToken>>,
    special_trie: SpecialCaseTrie,
    prefix_search: Option<SearchMatcher>,
    suffix_search: Option<SearchMatcher>,
    infix_finditer: Option<FindIterMatcher>,
    token_match: Option<SearchMatcher>,
    url_match: Option<SearchMatcher>,
    faster_heuristics: bool,
    max_cache_size: usize,
    cache: RwLock<PreshMap<CachedTokens>>,
}

impl Tokenizer {
    /// Create a [`Tokenizer`] with default `faster_heuristics = true` and `max_cache_size = 10_000`.
    pub fn new(
        vocab: Arc<Vocab>,
        rules: BTreeMap<String, Vec<SpecialCaseToken>>,
        prefix_search: Option<SearchMatcher>,
        suffix_search: Option<SearchMatcher>,
        infix_finditer: Option<FindIterMatcher>,
        token_match: Option<SearchMatcher>,
        url_match: Option<SearchMatcher>,
    ) -> Result<Self> {
        Self::with_options(
            vocab,
            rules,
            prefix_search,
            suffix_search,
            infix_finditer,
            token_match,
            url_match,
            true,
            DEFAULT_MAX_CACHE_SIZE,
        )
    }

    /// Create a [`Tokenizer`] with explicit `faster_heuristics` and `max_cache_size` settings.
    #[allow(clippy::too_many_arguments)]
    pub fn with_options(
        vocab: Arc<Vocab>,
        rules: BTreeMap<String, Vec<SpecialCaseToken>>,
        prefix_search: Option<SearchMatcher>,
        suffix_search: Option<SearchMatcher>,
        infix_finditer: Option<FindIterMatcher>,
        token_match: Option<SearchMatcher>,
        url_match: Option<SearchMatcher>,
        faster_heuristics: bool,
        max_cache_size: usize,
    ) -> Result<Self> {
        for (key, subtokens) in &rules {
            validate_special_case(key, subtokens)?;
        }

        let mut tokenizer = Self {
            vocab,
            rules,
            specials_by_hash: PreshMap::new(),
            special_trie: SpecialCaseTrie::default(),
            prefix_search,
            suffix_search,
            infix_finditer,
            token_match,
            url_match,
            faster_heuristics,
            max_cache_size,
            cache: RwLock::new(PreshMap::new()),
        };
        tokenizer.rebuild_special_structures()?;
        Ok(tokenizer)
    }

    /// Return a shared reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return the deterministic map of registered special-case tokenization rules.
    #[must_use]
    pub const fn rules(&self) -> &BTreeMap<String, Vec<SpecialCaseToken>> {
        &self.rules
    }

    /// Return the configured prefix matcher, if set.
    #[must_use]
    pub const fn prefix_search(&self) -> Option<&SearchMatcher> {
        self.prefix_search.as_ref()
    }

    /// Return the configured suffix matcher, if set.
    #[must_use]
    pub const fn suffix_search(&self) -> Option<&SearchMatcher> {
        self.suffix_search.as_ref()
    }

    /// Return the configured infix matcher, if set.
    #[must_use]
    pub const fn infix_finditer(&self) -> Option<&FindIterMatcher> {
        self.infix_finditer.as_ref()
    }

    /// Return the configured full/start token matcher, if set.
    #[must_use]
    pub const fn token_match(&self) -> Option<&SearchMatcher> {
        self.token_match.as_ref()
    }

    /// Return the configured URL matcher, if set.
    #[must_use]
    pub const fn url_match(&self) -> Option<&SearchMatcher> {
        self.url_match.as_ref()
    }

    /// Return whether Pass 2 special-case matching uses spaCy's `faster_heuristics` filter.
    #[must_use]
    pub const fn faster_heuristics(&self) -> bool {
        self.faster_heuristics
    }

    /// Return the maximum number of chunks stored in the internal cache.
    #[must_use]
    pub const fn max_cache_size(&self) -> usize {
        self.max_cache_size
    }

    /// Validate and register a special-case tokenization rule, invalidating the internal cache.
    ///
    /// Leaves existing rules and cache untouched if validation fails (`E997`, `E031`, or `E1005`).
    pub fn add_special_case(&mut self, key: &str, subtokens: Vec<SpecialCaseToken>) -> Result<()> {
        validate_special_case(key, &subtokens)?;

        let trie_orths = self.compute_trie_orths_for_rule(key)?;
        let hash = get_string_id(key);
        self.specials_by_hash.insert(hash, subtokens.clone());
        self.rules.insert(key.to_string(), subtokens);
        if let Some(orth_ids) = trie_orths {
            self.special_trie.insert(&orth_ids, key.to_string());
        }
        self.clear_cache()?;
        emit_debug(
            "tokenizer.add_special_case",
            "Registered special case and invalidated cache.",
        );
        Ok(())
    }

    /// Validate and replace all special-case tokenization rules, invalidating the internal cache.
    pub fn set_rules(&mut self, rules: BTreeMap<String, Vec<SpecialCaseToken>>) -> Result<()> {
        for (key, subtokens) in &rules {
            validate_special_case(key, subtokens)?;
        }
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.rules = rules;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Replace `prefix_search`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_prefix_search(&mut self, matcher: Option<SearchMatcher>) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            matcher.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.prefix_search = matcher;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Replace `suffix_search`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_suffix_search(&mut self, matcher: Option<SearchMatcher>) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            matcher.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.suffix_search = matcher;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Replace `infix_finditer`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_infix_finditer(&mut self, matcher: Option<FindIterMatcher>) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            matcher.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.infix_finditer = matcher;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Replace `token_match`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_token_match(&mut self, matcher: Option<SearchMatcher>) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            matcher.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.token_match = matcher;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Replace `url_match`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_url_match(&mut self, matcher: Option<SearchMatcher>) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            matcher.as_ref(),
            self.faster_heuristics,
        )?;
        self.url_match = matcher;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Toggle `faster_heuristics`, rebuild Pass 2 special-case patterns, and clear the cache.
    pub fn set_faster_heuristics(&mut self, faster_heuristics: bool) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            faster_heuristics,
        )?;
        self.faster_heuristics = faster_heuristics;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    /// Update the maximum chunk cache capacity and clear the cache.
    pub fn set_max_cache_size(&mut self, max_cache_size: usize) -> Result<()> {
        self.max_cache_size = max_cache_size;
        self.clear_cache()
    }

    /// Clear all cached chunk tokenizations.
    pub fn clear_cache(&mut self) -> Result<()> {
        let mut guard = self.write_cache()?;
        guard.clear();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_deserialized_state(
        &mut self,
        prefix_search: Option<Option<SearchMatcher>>,
        suffix_search: Option<Option<SearchMatcher>>,
        infix_finditer: Option<Option<FindIterMatcher>>,
        token_match: Option<Option<SearchMatcher>>,
        url_match: Option<Option<SearchMatcher>>,
        rules: Option<BTreeMap<String, Vec<SpecialCaseToken>>>,
        faster_heuristics: Option<bool>,
    ) -> Result<()> {
        let next_prefix = match prefix_search {
            Some(m) => m,
            None => self.prefix_search.clone(),
        };
        let next_suffix = match suffix_search {
            Some(m) => m,
            None => self.suffix_search.clone(),
        };
        let next_infix = match infix_finditer {
            Some(m) => m,
            None => self.infix_finditer.clone(),
        };
        let next_token = match token_match {
            Some(m) => m,
            None => self.token_match.clone(),
        };
        let next_url = match url_match {
            Some(m) => m,
            None => self.url_match.clone(),
        };
        let next_rules = match rules {
            Some(r) => r,
            None => self.rules.clone(),
        };
        let next_faster = faster_heuristics.unwrap_or(self.faster_heuristics);

        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &next_rules,
            next_prefix.as_ref(),
            next_suffix.as_ref(),
            next_infix.as_ref(),
            next_token.as_ref(),
            next_url.as_ref(),
            next_faster,
        )?;

        self.prefix_search = next_prefix;
        self.suffix_search = next_suffix;
        self.infix_finditer = next_infix;
        self.token_match = next_token;
        self.url_match = next_url;
        self.rules = next_rules;
        self.faster_heuristics = next_faster;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        self.clear_cache()
    }

    fn read_cache(&self) -> Result<RwLockReadGuard<'_, PreshMap<CachedTokens>>> {
        self.cache
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Tokenizer cache read lock poisoned")))
    }

    fn write_cache(&self) -> Result<RwLockWriteGuard<'_, PreshMap<CachedTokens>>> {
        self.cache
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Tokenizer cache write lock poisoned")))
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_special_structures(
        &self,
        rules: &BTreeMap<String, Vec<SpecialCaseToken>>,
        prefix_search: Option<&SearchMatcher>,
        suffix_search: Option<&SearchMatcher>,
        infix_finditer: Option<&FindIterMatcher>,
        token_match: Option<&SearchMatcher>,
        url_match: Option<&SearchMatcher>,
        faster_heuristics: bool,
    ) -> Result<(PreshMap<Vec<SpecialCaseToken>>, SpecialCaseTrie)> {
        let mut specials_by_hash = PreshMap::new();
        let mut special_trie = SpecialCaseTrie::default();
        let matchers = MatcherSet {
            prefix_search,
            suffix_search,
            infix_finditer,
            token_match,
            url_match,
        };

        for (key, subtokens) in rules {
            specials_by_hash.insert(get_string_id(key), subtokens.clone());
            if let Some(orth_ids) =
                compute_trie_orths_for_rule_with(key, &matchers, faster_heuristics)?
            {
                special_trie.insert(&orth_ids, key.clone());
            }
        }

        Ok((specials_by_hash, special_trie))
    }

    fn rebuild_special_structures(&mut self) -> Result<()> {
        let (specials_by_hash, special_trie) = self.stage_special_structures(
            &self.rules,
            self.prefix_search.as_ref(),
            self.suffix_search.as_ref(),
            self.infix_finditer.as_ref(),
            self.token_match.as_ref(),
            self.url_match.as_ref(),
            self.faster_heuristics,
        )?;
        self.specials_by_hash = specials_by_hash;
        self.special_trie = special_trie;
        Ok(())
    }

    fn compute_trie_orths_for_rule(&self, key: &str) -> Result<Option<Vec<HashId>>> {
        let matchers = self.matcher_set();
        compute_trie_orths_for_rule_with(key, &matchers, self.faster_heuristics)
    }

    const fn matcher_set(&self) -> MatcherSet<'_> {
        MatcherSet {
            prefix_search: self.prefix_search.as_ref(),
            suffix_search: self.suffix_search.as_ref(),
            infix_finditer: self.infix_finditer.as_ref(),
            token_match: self.token_match.as_ref(),
            url_match: self.url_match.as_ref(),
        }
    }

    /// Tokenize `text` non-destructively into a [`Doc`] satisfying `doc.text() == text`.
    ///
    /// Returns [`SpacyError::Domain`] (`E025`) if `text` has `>= 2^30` Unicode scalar values.
    pub fn tokenize(&self, text: &str) -> Result<Doc> {
        let char_count = text.chars().count();
        if char_count >= MAX_INPUT_CHAR_LEN {
            return Err(SpacyError::domain(
                "E025",
                format!("String is too long: {char_count} characters. Max is 2**30."),
            ));
        }
        if text.is_empty() {
            return Ok(Doc::new(Arc::clone(&self.vocab)));
        }

        emit_trace("tokenizer.tokenize", "Starting two-pass tokenization.");
        let mut pending = self.tokenize_affixes_pass1(text, true, true)?;
        self.apply_special_cases_pass2(&mut pending);

        let words: Vec<&str> = pending.iter().map(|t| t.text.as_str()).collect();
        let spaces: Vec<bool> = pending.iter().map(|t| t.space).collect();
        let mut doc = Doc::from_words(Arc::clone(&self.vocab), &words, Some(&spaces))?;

        for (idx, tok) in pending.iter().enumerate() {
            if let Some(ref norm) = tok.norm
                && let Some(mut tm) = doc.token_mut(idx)
            {
                tm.set_norm_str(norm)?;
            }
        }

        Ok(doc)
    }

    /// Lazily tokenize an iterator of texts in order.
    pub fn pipe<'a, I, S>(&'a self, texts: I) -> impl Iterator<Item = Result<Doc>> + 'a
    where
        I: IntoIterator<Item = S> + 'a,
        S: AsRef<str> + 'a,
    {
        texts.into_iter().map(move |t| self.tokenize(t.as_ref()))
    }

    /// Debug-tokenize `text` bypassing the internal cache, returning `(rule_label, token_text)`
    /// pairs for every non-whitespace token (`!token.is_space()`).
    ///
    /// Matches Python spaCy's `Tokenizer.explain()`: emits the 7 labels (`SPECIAL-1..N`,
    /// `TOKEN_MATCH`, `URL_MATCH`, `PREFIX`, `SUFFIX`, `INFIX`, `TOKEN`), skips standalone
    /// whitespace tokens, and shares Pass 1 and Pass 2 rule evaluation with [`Tokenizer::tokenize`].
    pub fn explain(&self, text: &str) -> Result<Vec<(String, String)>> {
        let char_count = text.chars().count();
        if char_count >= MAX_INPUT_CHAR_LEN {
            return Err(SpacyError::domain(
                "E025",
                format!("String is too long: {char_count} characters. Max is 2**30."),
            ));
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mut explained = self.explain_affixes_pass1(text)?;
        self.apply_special_cases_explain(text, &mut explained);
        Ok(explained
            .into_iter()
            .map(|tok| (tok.label, tok.text))
            .collect())
    }

    /// Serialize this tokenizer (and optionally its [`Vocab`]) into an `exclude`-filtered
    /// MessagePack bundle using spaCy's 8 canonical field keys.
    ///
    /// Returns [`SpacyError::Serialization`] if any non-excluded matcher slot contains a `Custom` callback.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        serialize::tokenizer_to_bytes(self, exclude)
    }

    /// Deserialize tokenizer state from a MessagePack bundle created by [`Tokenizer::to_bytes`].
    ///
    /// Preserves excluded fields, updates non-excluded fields (including `None` resets),
    /// rebuilds Pass 2 special-case structures, and clears the internal cache.
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        serialize::tokenizer_from_bytes(self, bytes, exclude)
    }

    /// Persist this tokenizer to a single binary file at `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        serialize::tokenizer_to_disk(self, path, exclude)
    }

    /// Load tokenizer state from a single binary file at `path` and clear the internal cache.
    pub fn from_disk(&mut self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        serialize::tokenizer_from_disk(self, path, exclude)
    }

    fn is_token_match(&self, text: &str) -> Result<bool> {
        self.matcher_set().is_token_match(text)
    }

    fn is_url_match(&self, text: &str) -> Result<bool> {
        self.matcher_set().is_url_match(text)
    }

    fn find_infix_spans(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.matcher_set().find_infix_spans(text)
    }

    fn lookup_cache(&self, key: HashId) -> Result<Option<CachedTokens>> {
        let guard = self.read_cache()?;
        Ok(guard.get(key).cloned())
    }

    fn store_cache(&self, key: HashId, words: Vec<String>) -> Result<()> {
        if words.is_empty() || self.max_cache_size == 0 {
            return Ok(());
        }
        let mut guard = self.write_cache()?;
        if guard.len() < self.max_cache_size && !guard.contains_key(key) {
            guard.insert(key, CachedTokens { words });
        }
        Ok(())
    }

    fn tokenize_affixes_pass1(
        &self,
        text: &str,
        with_special_cases: bool,
        use_cache: bool,
    ) -> Result<Vec<PendingToken>> {
        let mut tokens: Vec<PendingToken> = Vec::new();
        let Some(first_ch) = text.chars().next() else {
            return Ok(tokens);
        };

        let mut start = 0usize;
        let mut in_ws = first_ch.is_whitespace();

        for (byte_idx, ch) in text.char_indices() {
            if ch.is_whitespace() != in_ws {
                if start < byte_idx {
                    let span = &text[start..byte_idx];
                    self.tokenize_chunk(span, &mut tokens, with_special_cases, use_cache)?;
                }
                if ch == ' ' {
                    if let Some(last) = tokens.last_mut() {
                        last.space = true;
                    }
                    start = byte_idx + 1;
                } else {
                    start = byte_idx;
                }
                in_ws = !in_ws;
            }
        }

        if start < text.len() {
            let span = &text[start..];
            self.tokenize_chunk(span, &mut tokens, with_special_cases, use_cache)?;
            if let Some(last) = tokens.last_mut() {
                last.space = text.ends_with(' ') && !in_ws;
            }
        }

        Ok(tokens)
    }

    fn try_specials_or_cache(
        &self,
        key: HashId,
        out: &mut Vec<PendingToken>,
        has_special: &mut bool,
        with_special_cases: bool,
        use_cache: bool,
    ) -> Result<bool> {
        if with_special_cases && let Some(subtokens) = self.specials_by_hash.get(key) {
            for sub in subtokens {
                out.push(PendingToken {
                    text: sub.orth.clone(),
                    space: false,
                    norm: sub.norm().map(String::from),
                });
            }
            *has_special = true;
            return Ok(true);
        }

        if use_cache && let Some(cached) = self.lookup_cache(key)? {
            for word in cached.words {
                out.push(PendingToken {
                    text: word,
                    space: false,
                    norm: None,
                });
            }
            return Ok(true);
        }

        Ok(false)
    }

    fn tokenize_chunk(
        &self,
        span: &str,
        out: &mut Vec<PendingToken>,
        with_special_cases: bool,
        use_cache: bool,
    ) -> Result<()> {
        let orig_key = get_string_id(span);
        let mut has_special = false;
        if self.try_specials_or_cache(
            orig_key,
            out,
            &mut has_special,
            with_special_cases,
            use_cache,
        )? {
            return Ok(());
        }

        let orig_len = out.len();
        let specials = if with_special_cases {
            Some(&self.specials_by_hash)
        } else {
            None
        };
        let (prefixes, middle, suffixes) = split_affixes_with(span, &self.matcher_set(), specials)?;

        for prefix in prefixes {
            out.push(PendingToken {
                text: prefix.to_string(),
                space: false,
                norm: None,
            });
        }

        if !middle.is_empty() {
            let mid_key = get_string_id(middle);
            if !self.try_specials_or_cache(
                mid_key,
                out,
                &mut has_special,
                with_special_cases,
                use_cache,
            )? {
                if self.is_token_match(middle)? || self.is_url_match(middle)? {
                    out.push(PendingToken {
                        text: middle.to_string(),
                        space: false,
                        norm: None,
                    });
                } else {
                    let matches = self.find_infix_spans(middle)?;
                    if matches.is_empty() {
                        out.push(PendingToken {
                            text: middle.to_string(),
                            space: false,
                            norm: None,
                        });
                    } else {
                        let mut cursor = 0usize;
                        for (infix_start, infix_end) in matches {
                            if infix_start == 0 || infix_start < cursor {
                                continue;
                            }
                            if infix_start != cursor {
                                out.push(PendingToken {
                                    text: middle[cursor..infix_start].to_string(),
                                    space: false,
                                    norm: None,
                                });
                            }
                            if infix_start != infix_end {
                                out.push(PendingToken {
                                    text: middle[infix_start..infix_end].to_string(),
                                    space: false,
                                    norm: None,
                                });
                            }
                            cursor = infix_end;
                        }
                        if cursor < middle.len() {
                            out.push(PendingToken {
                                text: middle[cursor..].to_string(),
                                space: false,
                                norm: None,
                            });
                        }
                    }
                }
            }
        }

        for suffix in suffixes.into_iter().rev() {
            out.push(PendingToken {
                text: suffix.to_string(),
                space: false,
                norm: None,
            });
        }

        if use_cache && !has_special && out.len() > orig_len {
            let words: Vec<String> = out[orig_len..].iter().map(|t| t.text.clone()).collect();
            self.store_cache(orig_key, words)?;
        }

        Ok(())
    }

    fn split_affixes<'a>(
        &self,
        s: &'a str,
        with_special_cases: bool,
    ) -> Result<(Vec<&'a str>, &'a str, Vec<&'a str>)> {
        let specials = if with_special_cases {
            Some(&self.specials_by_hash)
        } else {
            None
        };
        split_affixes_with(s, &self.matcher_set(), specials)
    }

    fn apply_special_cases_pass2(&self, tokens: &mut Vec<PendingToken>) {
        if self.special_trie.is_empty() || tokens.is_empty() {
            return;
        }
        let orth_ids: Vec<HashId> = tokens.iter().map(|t| get_string_id(&t.text)).collect();
        let raw_matches = self.special_trie.find_matches(&orth_ids);
        if raw_matches.is_empty() {
            return;
        }

        let mut verified = Vec::new();
        for (start, end, key) in raw_matches {
            if span_reconstructed_text(&tokens[start..end]) == key {
                verified.push(CandidateSpan {
                    start,
                    end,
                    key: key.to_string(),
                });
            }
        }
        if verified.is_empty() {
            return;
        }

        let accepted = filter_special_spans(verified, tokens.len());
        let mut rebuilt = Vec::with_capacity(tokens.len());
        let mut cursor = 0usize;

        for span in accepted {
            while cursor < span.start {
                rebuilt.push(tokens[cursor].clone());
                cursor += 1;
            }
            if let Some(rule_tokens) = self.rules.get(&span.key) {
                let final_space = tokens[span.end - 1].space;
                let last_rule_idx = rule_tokens.len() - 1;
                for (j, sub) in rule_tokens.iter().enumerate() {
                    rebuilt.push(PendingToken {
                        text: sub.orth.clone(),
                        space: if j == last_rule_idx {
                            final_space
                        } else {
                            false
                        },
                        norm: sub.norm().map(String::from),
                    });
                }
            } else {
                for tok in &tokens[span.start..span.end] {
                    rebuilt.push(tok.clone());
                }
            }
            cursor = span.end;
        }

        while cursor < tokens.len() {
            rebuilt.push(tokens[cursor].clone());
            cursor += 1;
        }

        *tokens = rebuilt;
    }

    fn explain_affixes_pass1(&self, text: &str) -> Result<Vec<ExplainedToken>> {
        let mut out: Vec<ExplainedToken> = Vec::new();
        let Some(first_ch) = text.chars().next() else {
            return Ok(out);
        };

        let mut start = 0usize;
        let mut in_ws = first_ch.is_whitespace();

        for (byte_idx, ch) in text.char_indices() {
            if ch.is_whitespace() != in_ws {
                if start < byte_idx && !in_ws {
                    self.explain_chunk(text, start, byte_idx, &mut out)?;
                }
                if ch == ' ' {
                    start = byte_idx + 1;
                } else {
                    start = byte_idx;
                }
                in_ws = !in_ws;
            }
        }

        if start < text.len() && !in_ws {
            self.explain_chunk(text, start, text.len(), &mut out)?;
        }

        Ok(out)
    }

    fn explain_chunk(
        &self,
        full_text: &str,
        chunk_start: usize,
        chunk_end: usize,
        out: &mut Vec<ExplainedToken>,
    ) -> Result<()> {
        let span = &full_text[chunk_start..chunk_end];
        let key = get_string_id(span);
        if let Some(subtokens) = self.specials_by_hash.get(key) {
            push_explained_special(subtokens, chunk_start, out);
            return Ok(());
        }

        let (prefixes, middle, suffixes) = self.split_affixes(span, true)?;
        let mut cursor = chunk_start;

        for prefix in prefixes {
            let end = cursor + prefix.len();
            out.push(ExplainedToken {
                label: String::from("PREFIX"),
                text: prefix.to_string(),
                byte_start: cursor,
                byte_end: end,
            });
            cursor = end;
        }

        if !middle.is_empty() {
            let mid_start = cursor;
            let mid_end = mid_start + middle.len();
            let mid_key = get_string_id(middle);

            if let Some(subtokens) = self.specials_by_hash.get(mid_key) {
                push_explained_special(subtokens, mid_start, out);
            } else if self.is_token_match(middle)? {
                out.push(ExplainedToken {
                    label: String::from("TOKEN_MATCH"),
                    text: middle.to_string(),
                    byte_start: mid_start,
                    byte_end: mid_end,
                });
            } else if self.is_url_match(middle)? {
                out.push(ExplainedToken {
                    label: String::from("URL_MATCH"),
                    text: middle.to_string(),
                    byte_start: mid_start,
                    byte_end: mid_end,
                });
            } else {
                let matches = self.find_infix_spans(middle)?;
                if matches.is_empty() {
                    out.push(ExplainedToken {
                        label: String::from("TOKEN"),
                        text: middle.to_string(),
                        byte_start: mid_start,
                        byte_end: mid_end,
                    });
                } else {
                    let mut local = 0usize;
                    for (infix_start, infix_end) in matches {
                        if infix_start == 0 || infix_start < local {
                            continue;
                        }
                        if infix_start != local {
                            out.push(ExplainedToken {
                                label: String::from("TOKEN"),
                                text: middle[local..infix_start].to_string(),
                                byte_start: mid_start + local,
                                byte_end: mid_start + infix_start,
                            });
                        }
                        if infix_start != infix_end {
                            out.push(ExplainedToken {
                                label: String::from("INFIX"),
                                text: middle[infix_start..infix_end].to_string(),
                                byte_start: mid_start + infix_start,
                                byte_end: mid_start + infix_end,
                            });
                        }
                        local = infix_end;
                    }
                    if local < middle.len() {
                        out.push(ExplainedToken {
                            label: String::from("TOKEN"),
                            text: middle[local..].to_string(),
                            byte_start: mid_start + local,
                            byte_end: mid_end,
                        });
                    }
                }
            }
            cursor = mid_end;
        }

        for suffix in suffixes.into_iter().rev() {
            let end = cursor + suffix.len();
            out.push(ExplainedToken {
                label: String::from("SUFFIX"),
                text: suffix.to_string(),
                byte_start: cursor,
                byte_end: end,
            });
            cursor = end;
        }

        Ok(())
    }

    fn apply_special_cases_explain(&self, full_text: &str, tokens: &mut Vec<ExplainedToken>) {
        if self.special_trie.is_empty() || tokens.is_empty() {
            return;
        }
        let orth_ids: Vec<HashId> = tokens.iter().map(|t| get_string_id(&t.text)).collect();
        let raw_matches = self.special_trie.find_matches(&orth_ids);
        if raw_matches.is_empty() {
            return;
        }

        let mut verified = Vec::new();
        for (start, end, key) in raw_matches {
            let byte_start = tokens[start].byte_start;
            let byte_end = tokens[end - 1].byte_end;
            if &full_text[byte_start..byte_end] == key {
                verified.push(CandidateSpan {
                    start,
                    end,
                    key: key.to_string(),
                });
            }
        }
        if verified.is_empty() {
            return;
        }

        let accepted = filter_special_spans(verified, tokens.len());
        let mut rebuilt = Vec::with_capacity(tokens.len());
        let mut cursor = 0usize;

        for span in accepted {
            while cursor < span.start {
                rebuilt.push(tokens[cursor].clone());
                cursor += 1;
            }
            if let Some(rule_tokens) = self.rules.get(&span.key) {
                push_explained_special(rule_tokens, tokens[span.start].byte_start, &mut rebuilt);
            } else {
                for tok in &tokens[span.start..span.end] {
                    rebuilt.push(tok.clone());
                }
            }
            cursor = span.end;
        }

        while cursor < tokens.len() {
            rebuilt.push(tokens[cursor].clone());
            cursor += 1;
        }

        *tokens = rebuilt;
    }
}

struct MatcherSet<'a> {
    prefix_search: Option<&'a SearchMatcher>,
    suffix_search: Option<&'a SearchMatcher>,
    infix_finditer: Option<&'a FindIterMatcher>,
    token_match: Option<&'a SearchMatcher>,
    url_match: Option<&'a SearchMatcher>,
}

impl MatcherSet<'_> {
    fn is_token_match(&self, text: &str) -> Result<bool> {
        match self.token_match {
            Some(m) => m.is_match_at_start(text),
            None => Ok(false),
        }
    }

    fn is_url_match(&self, text: &str) -> Result<bool> {
        match self.url_match {
            Some(m) => m.is_match_at_start(text),
            None => Ok(false),
        }
    }

    fn find_prefix_len(&self, text: &str) -> Result<usize> {
        let Some(matcher) = self.prefix_search else {
            return Ok(0);
        };
        let Some((start, end)) = matcher.find(text)? else {
            return Ok(0);
        };
        let len = end - start;
        if len > text.len() || !text.is_char_boundary(len) {
            return Err(SpacyError::InvalidInput(format!(
                "prefix_search match length {len} is not a valid UTF-8 boundary in '{text}'"
            )));
        }
        Ok(len)
    }

    fn find_suffix_len(&self, text: &str) -> Result<usize> {
        let Some(matcher) = self.suffix_search else {
            return Ok(0);
        };
        let Some((start, end)) = matcher.find(text)? else {
            return Ok(0);
        };
        let len = end - start;
        if len > text.len() || !text.is_char_boundary(text.len() - len) {
            return Err(SpacyError::InvalidInput(format!(
                "suffix_search match length {len} is not a valid UTF-8 boundary in '{text}'"
            )));
        }
        Ok(len)
    }

    fn find_infix_spans(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        let Some(matcher) = self.infix_finditer else {
            return Ok(Vec::new());
        };
        matcher.find_all(text)
    }
}

fn split_affixes_with<'a>(
    mut s: &'a str,
    matchers: &MatcherSet<'_>,
    specials: Option<&PreshMap<Vec<SpecialCaseToken>>>,
) -> Result<(Vec<&'a str>, &'a str, Vec<&'a str>)> {
    let mut prefixes: Vec<&'a str> = Vec::new();
    let mut suffixes: Vec<&'a str> = Vec::new();
    let mut last_size = 0usize;

    while !s.is_empty() && s.len() != last_size {
        if matchers.is_token_match(s)? {
            break;
        }
        if specials.is_some_and(|m| m.contains_key(get_string_id(s))) {
            break;
        }
        last_size = s.len();

        let pre_len = matchers.find_prefix_len(s)?;
        if pre_len != 0 {
            let prefix = &s[..pre_len];
            let minus_pre = &s[pre_len..];
            if !minus_pre.is_empty()
                && specials.is_some_and(|m| m.contains_key(get_string_id(minus_pre)))
            {
                prefixes.push(prefix);
                s = minus_pre;
                break;
            }
        }

        let suf_len = matchers.find_suffix_len(&s[pre_len..])?;
        if suf_len != 0 {
            let suffix_start = s.len() - suf_len;
            let suffix = &s[suffix_start..];
            let minus_suf = &s[..suffix_start];
            if !minus_suf.is_empty()
                && specials.is_some_and(|m| m.contains_key(get_string_id(minus_suf)))
            {
                suffixes.push(suffix);
                s = minus_suf;
                break;
            }
        }

        if pre_len != 0 && suf_len != 0 && pre_len + suf_len <= s.len() {
            let prefix = &s[..pre_len];
            let suffix = &s[s.len() - suf_len..];
            prefixes.push(prefix);
            suffixes.push(suffix);
            s = &s[pre_len..s.len() - suf_len];
        } else if pre_len != 0 {
            prefixes.push(&s[..pre_len]);
            s = &s[pre_len..];
        } else if suf_len != 0 {
            suffixes.push(&s[s.len() - suf_len..]);
            s = &s[..s.len() - suf_len];
        }
    }

    Ok((prefixes, s, suffixes))
}

fn compute_trie_orths_for_rule_with(
    key: &str,
    matchers: &MatcherSet<'_>,
    faster_heuristics: bool,
) -> Result<Option<Vec<HashId>>> {
    let needs_matcher = !faster_heuristics
        || matchers.find_prefix_len(key)? > 0
        || !matchers.find_infix_spans(key)?.is_empty()
        || matchers.find_suffix_len(key)? > 0
        || key.contains(' ');
    if !needs_matcher {
        return Ok(None);
    }

    let mut orth_ids: Vec<HashId> = Vec::new();
    let Some(first_ch) = key.chars().next() else {
        return Ok(None);
    };

    let mut start = 0usize;
    let mut in_ws = first_ch.is_whitespace();
    let mut chunks: Vec<&str> = Vec::new();

    for (byte_idx, ch) in key.char_indices() {
        if ch.is_whitespace() != in_ws {
            if start < byte_idx {
                chunks.push(&key[start..byte_idx]);
            }
            if ch == ' ' {
                start = byte_idx + 1;
            } else {
                start = byte_idx;
            }
            in_ws = !in_ws;
        }
    }
    if start < key.len() {
        chunks.push(&key[start..]);
    }

    for chunk in chunks {
        let (prefixes, middle, suffixes) = split_affixes_with(chunk, matchers, None)?;
        for p in prefixes {
            orth_ids.push(get_string_id(p));
        }
        if !middle.is_empty() {
            if matchers.is_token_match(middle)? || matchers.is_url_match(middle)? {
                orth_ids.push(get_string_id(middle));
            } else {
                let matches = matchers.find_infix_spans(middle)?;
                if matches.is_empty() {
                    orth_ids.push(get_string_id(middle));
                } else {
                    let mut cursor = 0usize;
                    for (infix_start, infix_end) in matches {
                        if infix_start == 0 || infix_start < cursor {
                            continue;
                        }
                        if infix_start != cursor {
                            orth_ids.push(get_string_id(&middle[cursor..infix_start]));
                        }
                        if infix_start != infix_end {
                            orth_ids.push(get_string_id(&middle[infix_start..infix_end]));
                        }
                        cursor = infix_end;
                    }
                    if cursor < middle.len() {
                        orth_ids.push(get_string_id(&middle[cursor..]));
                    }
                }
            }
        }
        for s in suffixes.into_iter().rev() {
            orth_ids.push(get_string_id(s));
        }
    }

    if orth_ids.is_empty() {
        Ok(None)
    } else {
        Ok(Some(orth_ids))
    }
}

fn push_explained_special(
    subtokens: &[SpecialCaseToken],
    mut byte_cursor: usize,
    out: &mut Vec<ExplainedToken>,
) {
    for (idx, sub) in subtokens.iter().enumerate() {
        let end = byte_cursor + sub.orth.len();
        out.push(ExplainedToken {
            label: format!("SPECIAL-{}", idx + 1),
            text: sub.orth.clone(),
            byte_start: byte_cursor,
            byte_end: end,
        });
        byte_cursor = end;
    }
}

fn span_reconstructed_text(slice: &[PendingToken]) -> String {
    let mut out = String::new();
    let last_idx = slice.len().saturating_sub(1);
    for (i, tok) in slice.iter().enumerate() {
        out.push_str(&tok.text);
        if i < last_idx && tok.space {
            out.push(' ');
        }
    }
    out
}

impl DocTokenizer for Tokenizer {
    fn tokenize(&self, text: &str) -> Result<Doc> {
        Self::tokenize(self, text)
    }

    fn explain(&self, text: &str) -> Result<Vec<(String, String)>> {
        Self::explain(self, text)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        Self::to_bytes(self, exclude)
    }

    fn from_bytes(&mut self, data: &[u8], exclude: &[&str]) -> Result<()> {
        Self::from_bytes(self, data, exclude)
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        Self::to_disk(self, path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        Self::from_disk(self, path, exclude)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defaults::{
        LanguageDefaults, compile_infix_regex, compile_prefix_regex, compile_suffix_regex,
    };
    use spacy_core::attrs::AttrId;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn default_tokenizer() -> Tokenizer {
        let defaults = LanguageDefaults::base();
        let vocab = defaults.create_vocab().unwrap();
        defaults.create_tokenizer(vocab).unwrap()
    }

    fn temp_file(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_lang_tok_{label}_{}_{seq}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn tokenizer_types_satisfy_send_and_sync() {
        assert_send_sync::<Tokenizer>();
        assert_send_sync::<SearchMatcher>();
        assert_send_sync::<FindIterMatcher>();
        assert_send_sync::<SpecialCaseToken>();
    }

    #[test]
    fn lossless_text_and_whitespace_semantics() {
        let tok = default_tokenizer();
        let samples = [
            "",
            " ",
            "   ",
            " hello",
            "hello ",
            "hello  ",
            "lorem ipsum",
            "lorem  ipsum",
            "lorem\nipsum",
            "lorem \nipsum",
            "lorem  \nipsum",
            "lorem \n ipsum",
            "\t\n  hello\u{00a0}world  \n",
            "안녕하세요, (세상)! 🍕🍔😵LOL",
            "Check https://spacy.io/usage and (http://foo.com/blah_(wikipedia)#cite-1).",
            "well-known state-of-the-art \"quoted\"... NASDAQ:GOOG °C.",
            "I went for 40.3, and got home by 10.0.",
        ];

        for text in samples {
            let doc = tok.tokenize(text).unwrap();
            assert_eq!(doc.text(), text, "lossless mismatch for {text:?}");
        }

        // Empty input produces 0 tokens.
        assert_eq!(tok.tokenize("").unwrap().len(), 0);

        // Exact whitespace cases matching spacy/tests/tokenizer/test_whitespace.py.
        assert_eq!(tok.tokenize("lorem ipsum").unwrap().len(), 2);
        let dbl = tok.tokenize("lorem  ipsum").unwrap();
        assert_eq!(dbl.len(), 3);
        assert_eq!(dbl.get(1).unwrap().text(), " ");

        let nl = tok.tokenize("lorem\nipsum").unwrap();
        assert_eq!(nl.len(), 3);
        assert_eq!(nl.get(1).unwrap().text(), "\n");

        assert_eq!(tok.tokenize("lorem \nipsum").unwrap().len(), 3);
        assert_eq!(tok.tokenize("lorem  \nipsum").unwrap().len(), 3);
        assert_eq!(tok.tokenize("lorem \n ipsum").unwrap().len(), 3);

        // NBSP special case sets NORM = "  ".
        let nbsp = tok.tokenize("a\u{00a0}b").unwrap();
        assert_eq!(nbsp.len(), 3);
        assert_eq!(nbsp.get(1).unwrap().norm_().unwrap().as_ref(), "  ");

        // Degree multi-token base exception.
        let deg = tok.tokenize("°C.").unwrap();
        let deg_texts: Vec<&str> = deg.iter().map(|t| t.text()).collect();
        assert_eq!(deg_texts, vec!["°", "C", "."]);
    }

    #[test]
    fn special_cases_validation_norm_and_atomic_rejection() {
        let mut tok = default_tokenizer();
        tok.add_special_case(
            "lorem",
            vec![
                SpecialCaseToken::with_norm("lo", "LO"),
                SpecialCaseToken::orth("rem"),
            ],
        )
        .unwrap();

        let doc = tok.tokenize("lorem").unwrap();
        assert_eq!(doc.len(), 2);
        assert_eq!(doc.get(0).unwrap().text(), "lo");
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "LO");
        assert_eq!(doc.get(1).unwrap().text(), "rem");

        let count_before = tok.rules().len();
        // Empty key -> E997.
        assert_eq!(
            tok.add_special_case("", vec![SpecialCaseToken::orth("a")])
                .unwrap_err()
                .code(),
            Some("E997")
        );
        // Empty subtokens -> E997.
        assert_eq!(
            tok.add_special_case("abc", vec![]).unwrap_err().code(),
            Some("E997")
        );
        // Empty subtoken orth -> E031.
        assert_eq!(
            tok.add_special_case(
                "abc",
                vec![SpecialCaseToken::orth(""), SpecialCaseToken::orth("abc")]
            )
            .unwrap_err()
            .code(),
            Some("E031")
        );
        // Concat mismatch -> E997.
        assert_eq!(
            tok.add_special_case("abc", vec![SpecialCaseToken::orth("ab")])
                .unwrap_err()
                .code(),
            Some("E997")
        );
        // Disallowed attr -> E1005.
        let mut bad_attrs = BTreeMap::new();
        bad_attrs.insert(AttrId::Lemma, String::from("x"));
        assert_eq!(
            tok.add_special_case("abc", vec![SpecialCaseToken::new("abc", bad_attrs)])
                .unwrap_err()
                .code(),
            Some("E1005")
        );
        assert_eq!(tok.rules().len(), count_before);
    }

    #[test]
    fn pass2_special_cases_faster_heuristics_and_cache_invalidation() {
        // Multi-word and affix-containing special cases.
        let mut tok = default_tokenizer();
        tok.add_special_case("_SPECIAL_", vec![SpecialCaseToken::orth("_SPECIAL_")])
            .unwrap();
        tok.add_special_case("A/B", vec![SpecialCaseToken::orth("A/B")])
            .unwrap();
        tok.add_special_case("a b c", vec![SpecialCaseToken::orth("a b c")])
            .unwrap();

        let doc = tok.tokenize(r#"(((_SPECIAL_ A/B, A/B-A/B")"#).unwrap();
        let texts: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            texts,
            vec![
                "(",
                "(",
                "(",
                "_SPECIAL_",
                "A/B",
                ",",
                "A/B",
                "-",
                "A/B",
                "\"",
                ")"
            ]
        );

        let spaced = tok.tokenize("a b c ").unwrap();
        assert_eq!(spaced.len(), 1);
        assert_eq!(spaced.get(0).unwrap().text(), "a b c");
        assert_eq!(spaced.text(), "a b c ");

        // issue #10086: faster_heuristics controls infix-embedded plain special cases.
        let mut tok2 = default_tokenizer();
        tok2.add_special_case(
            "don't",
            vec![SpecialCaseToken::orth("do"), SpecialCaseToken::orth("n't")],
        )
        .unwrap();

        // With faster_heuristics = true (default): "don't" has no prefix/suffix/infix/space.
        let doc_fast = tok2.tokenize("No--don't see").unwrap();
        let fast_texts: Vec<&str> = doc_fast.iter().map(|t| t.text()).collect();
        assert_eq!(fast_texts, vec!["No", "--", "don't", "see"]);

        // With faster_heuristics = false: Pass 2 matches "don't" inside infix split.
        tok2.set_faster_heuristics(false).unwrap();
        let doc_full = tok2.tokenize("No--don't see").unwrap();
        let full_texts: Vec<&str> = doc_full.iter().map(|t| t.text()).collect();
        assert_eq!(full_texts, vec!["No", "--", "do", "n't", "see"]);

        // Matcher replacement invalidates cache.
        let vocab = Arc::new(Vocab::new());
        let suffix = SearchMatcher::from_pattern(r"\.$").unwrap();
        let mut tok3 =
            Tokenizer::new(vocab, BTreeMap::new(), None, Some(suffix), None, None, None).unwrap();
        assert_eq!(
            tok3.tokenize("a.")
                .unwrap()
                .iter()
                .map(|t| t.text())
                .collect::<Vec<_>>(),
            vec!["a", "."]
        );
        tok3.set_suffix_search(None).unwrap();
        assert_eq!(
            tok3.tokenize("a.")
                .unwrap()
                .iter()
                .map(|t| t.text())
                .collect::<Vec<_>>(),
            vec!["a."]
        );
    }

    #[test]
    fn explain_labels_and_one_to_one_non_space_token_parity() {
        let mut tok = default_tokenizer();
        tok.set_token_match(Some(SearchMatcher::from_pattern(r"^ID-\d+$").unwrap()))
            .unwrap();
        tok.add_special_case("a b", vec![SpecialCaseToken::orth("a b")])
            .unwrap();

        let sentences = [
            "Hello, (world)!",
            "Visit https://spacy.io and ID-42 now.",
            "a  b\n\t°C. well-known A/B",
            "a b and : ]",
            "can you still dunk?🍕🍔😵LOL",
        ];

        for sentence in sentences {
            let doc = tok.tokenize(sentence).unwrap();
            let non_space_tokens: Vec<&str> = doc
                .iter()
                .filter(|t| !t.is_space())
                .map(|t| t.text())
                .collect();
            let explained = tok.explain(sentence).unwrap();
            let explained_tokens: Vec<&str> = explained.iter().map(|(_, s)| s.as_str()).collect();
            assert_eq!(
                non_space_tokens, explained_tokens,
                "explain mismatch for {sentence:?}"
            );
        }

        // Verify all 7 canonical spaCy explain labels.
        let detail = tok
            .explain("(ID-99) https://spacy.io well-known °C.")
            .unwrap();
        let labels: Vec<&str> = detail.iter().map(|(l, _)| l.as_str()).collect();
        assert!(labels.contains(&"PREFIX"));
        assert!(labels.contains(&"TOKEN_MATCH"));
        assert!(labels.contains(&"SUFFIX"));
        assert!(labels.contains(&"URL_MATCH"));
        assert!(labels.contains(&"TOKEN"));
        assert!(labels.contains(&"INFIX"));
        assert!(labels.contains(&"SPECIAL-1"));
        assert!(labels.contains(&"SPECIAL-2"));
        assert!(labels.contains(&"SPECIAL-3"));
    }

    #[test]
    fn custom_matchers_prefix_suffix_infix_and_pipe_streaming() {
        let vocab = Arc::new(Vocab::new());
        let prefix = SearchMatcher::from_custom(|s| {
            if s.starts_with('#') {
                Some((0, 1))
            } else {
                None
            }
        });
        let infix = FindIterMatcher::from_custom(|s| {
            s.match_indices('/')
                .map(|(idx, _)| (idx, idx + 1))
                .collect()
        });
        let tok = Tokenizer::new(
            vocab,
            BTreeMap::new(),
            Some(prefix),
            None,
            Some(infix),
            None,
            None,
        )
        .unwrap();

        let docs: Vec<Doc> = tok
            .pipe(["#foo/bar", "baz/qux"])
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(
            docs[0].iter().map(|t| t.text()).collect::<Vec<_>>(),
            vec!["#", "foo", "/", "bar"]
        );
        assert_eq!(
            docs[1].iter().map(|t| t.text()).collect::<Vec<_>>(),
            vec!["baz", "/", "qux"]
        );

        // Prefix/suffix lookbehind overlap (spacy test_tokenizer_prefix_suffix_overlap_lookbehind).
        let vocab2 = Arc::new(Vocab::new());
        let pre = compile_prefix_regex(&[String::from("a(?=.)")]).unwrap();
        let suf = compile_suffix_regex(&[String::from(r"(?<=\w)\."), String::from(r"(?<=a)\d+\.")])
            .unwrap();
        let tok2 = Tokenizer::new(
            vocab2,
            BTreeMap::new(),
            Some(pre),
            Some(suf),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            tok2.tokenize("a10.")
                .unwrap()
                .iter()
                .map(|t| t.text())
                .collect::<Vec<_>>(),
            vec!["a", "10", "."]
        );

        // Infix starting at offset 0 is skipped (spacy test_tokenizer_infix_prefix).
        let vocab3 = Arc::new(Vocab::new());
        let inf = compile_infix_regex(&[String::from("±")]).unwrap();
        let suf3 = compile_suffix_regex(&[String::from("%")]).unwrap();
        let tok3 = Tokenizer::new(
            vocab3,
            BTreeMap::new(),
            None,
            Some(suf3),
            Some(inf),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            tok3.tokenize("±10%")
                .unwrap()
                .iter()
                .map(|t| t.text())
                .collect::<Vec<_>>(),
            vec!["±10", "%"]
        );
    }

    #[test]
    fn serialization_roundtrip_exclude_preservation_and_custom_error() {
        let mut tok = default_tokenizer();
        tok.set_faster_heuristics(false).unwrap();
        tok.add_special_case(
            "foo-bar",
            vec![SpecialCaseToken::with_norm("foo-bar", "FOOBAR")],
        )
        .unwrap();
        let _ = tok.tokenize("foo-bar hello.").unwrap();

        // Full bytes roundtrip.
        let bytes = tok.to_bytes(&[]).unwrap();
        let fresh_vocab = Arc::new(Vocab::new());
        let mut loaded =
            Tokenizer::new(fresh_vocab, BTreeMap::new(), None, None, None, None, None).unwrap();
        loaded.from_bytes(&bytes, &[]).unwrap();
        assert!(!loaded.faster_heuristics());
        assert_eq!(loaded.rules().len(), tok.rules().len());
        let doc = loaded.tokenize("foo-bar hello.").unwrap();
        assert_eq!(doc.get(0).unwrap().text(), "foo-bar");
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "FOOBAR");
        assert_eq!(loaded.to_bytes(&[]).unwrap(), bytes);

        // Single-file disk roundtrip.
        let file = temp_file("roundtrip");
        tok.to_disk(&file, &[]).unwrap();
        assert!(file.is_file());
        let mut from_disk_tok = Tokenizer::new(
            Arc::new(Vocab::new()),
            BTreeMap::new(),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        from_disk_tok.from_disk(&file, &[]).unwrap();
        assert_eq!(from_disk_tok.to_bytes(&[]).unwrap(), bytes);
        let _ = std::fs::remove_file(&file);

        // Exclude preserves existing slot during from_bytes and skips Custom callback during to_bytes.
        let custom_prefix = SearchMatcher::from_custom(|s| {
            if s.starts_with('@') {
                Some((0, 1))
            } else {
                None
            }
        });
        let custom_tok = Tokenizer::new(
            Arc::new(Vocab::new()),
            BTreeMap::new(),
            Some(custom_prefix),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(matches!(
            custom_tok.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));
        let partial_bytes = custom_tok.to_bytes(&["prefix_search", "vocab"]).unwrap();

        let mut target = default_tokenizer();
        let orig_prefix_pattern = target
            .prefix_search()
            .and_then(SearchMatcher::pattern)
            .map(str::to_string);
        target
            .from_bytes(&partial_bytes, &["prefix_search", "vocab"])
            .unwrap();
        assert_eq!(
            target
                .prefix_search()
                .and_then(SearchMatcher::pattern)
                .map(str::to_string),
            orig_prefix_pattern
        );
        assert!(target.suffix_search().is_none());
    }

    #[test]
    fn multithreaded_concurrent_tokenize_and_explain_stress() {
        let tok = Arc::new(default_tokenizer());
        let inputs = [
            "Hello, (world)! Visit https://spacy.io/usage.",
            "well-known state-of-the-art °C. 10.5% €42",
            "안녕하세요,  다국어\n토크나이저 테스트! 🍕",
            "NASDAQ:GOOG mailto:foo@bar.com a. b. c.",
        ];

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for worker in 0..8 {
                let tok = Arc::clone(&tok);
                handles.push(scope.spawn(move || {
                    for iter in 0..25 {
                        let text = inputs[(worker + iter) % inputs.len()];
                        let doc = tok.tokenize(text).unwrap();
                        assert_eq!(doc.text(), text);
                        let explained = tok.explain(text).unwrap();
                        let non_space: Vec<&str> = doc
                            .iter()
                            .filter(|t| !t.is_space())
                            .map(|t| t.text())
                            .collect();
                        let exp_texts: Vec<&str> =
                            explained.iter().map(|(_, s)| s.as_str()).collect();
                        assert_eq!(non_space, exp_texts);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
    }
}
