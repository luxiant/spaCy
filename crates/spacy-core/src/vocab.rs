//! Thread-safe shared vocabulary (`Vocab`) coordinating [`StringStore`], cached [`Lexeme`]s,
//! [`Morphology`], [`Lookups`], [`LexAttrGetters`], stop words, and [`Vectors`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::map::PreshMap;

use crate::attrs::AttrId;
use crate::lex_attrs::LexAttrGetters;
use crate::lexeme::Lexeme;
use crate::lookups::Lookups;
use crate::morphology::Morphology;
use crate::strings::{StringStore, get_string_id};
use crate::structs::{DEFAULT_OOV_PROB, EMPTY_LEXEME, LexemeData, OOV_RANK};
use crate::tokens::underscore::{ExtensionRegistry, ExtensionSpec, ExtensionTarget};
use crate::typedefs::HashId;
use crate::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, ensure_path, from_bytes_map, from_disk_dir,
    to_bytes_map, to_disk_dir,
};
use crate::vectors::Vectors;

// DD:DQ-35 — Expose snapshot Lexeme queries and explicit Vocab mutation methods.
// DD:DQ-36 — Allow injecting custom LexAttrGetters and stop words into Vocab.
// DD:DQ-39 — Separate RwLock domains in Vocab and forbid nested lock acquisition on cache miss.
// DD:DQ-119 — Guard dense Vectors behind an independent RwLock<Vectors> on Vocab without nested locks.
// DD:DQ-41 — Delegate Vocab exclude-filtered serialization to spacy_core::util helpers.
// DD:DQ-51 — Embed independent RwLock<ExtensionRegistry> lock domain inside Vocab.

/// Writing system metadata associated with a [`Vocab`], matching spaCy's `BaseDefaults.writing_system`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WritingSystem {
    /// Text direction (`"ltr"` or `"rtl"`).
    pub direction: String,
    /// Whether the script distinguishes uppercase and lowercase letters.
    pub has_case: bool,
    /// Whether the script uses alphabetic letters.
    pub has_letters: bool,
}

impl Default for WritingSystem {
    fn default() -> Self {
        Self {
            direction: String::from("ltr"),
            has_case: true,
            has_letters: true,
        }
    }
}

/// Configuration options for constructing a customized [`Vocab`].
#[derive(Debug, Clone)]
pub struct VocabOptions {
    /// Optional pre-existing shared [`StringStore`].
    pub strings: Option<Arc<StringStore>>,
    /// Optional initial [`Lookups`] container.
    pub lookups: Option<Lookups>,
    /// Optional custom [`LexAttrGetters`] overriding language-neutral defaults.
    pub lex_attr_getters: Option<LexAttrGetters>,
    /// Optional initial stop word set (matched case-insensitively on lowercase text).
    pub stop_words: BTreeSet<String>,
    /// Writing system metadata.
    pub writing_system: WritingSystem,
    /// Default log-probability assigned to newly initialized lexemes (`-20.0`).
    pub oov_prob: f32,
    /// Language code string (for example `"en"` or `""`).
    pub lang: String,
    /// Optional name for the default [`Vectors`] table when `vectors` is `None`.
    pub vectors_name: Option<String>,
    /// Optional pre-constructed [`Vectors`] table (takes precedence over `vectors_name`).
    pub vectors: Option<Vectors>,
}

impl Default for VocabOptions {
    fn default() -> Self {
        Self {
            strings: None,
            lookups: None,
            lex_attr_getters: None,
            stop_words: BTreeSet::new(),
            writing_system: WritingSystem::default(),
            oov_prob: DEFAULT_OOV_PROB,
            lang: String::new(),
            vectors_name: None,
            vectors: None,
        }
    }
}

#[derive(Debug, Default)]
struct LexemeTable {
    map: PreshMap<LexemeData>,
    order: Vec<HashId>,
}

/// Shared, thread-safe vocabulary holding interned strings, lazily initialized lexemes,
/// morphological analyses, lookup tables, lexical attribute getters, stop words, and vectors.
///
/// Corresponds to Python `spacy.vocab.Vocab`.
///
/// # Thread Safety
///
/// `Vocab` implements `Send + Sync` and is shared across [`Doc`](crate::Doc)s via
/// `Arc<Vocab>`. Cache misses release the `lexemes` read lock before interning
/// strings or computing lexical attributes, preventing lock-order deadlocks.
///
/// # Differences from Upstream
///
/// Custom `Doc`/`Token`/`Span` extensions are registered on a specific `Vocab`
/// rather than global class attributes, allowing isolated concurrent pipelines.
///
/// # Examples
///
/// ```rust
/// use spacy_core::Vocab;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Vocab::new();
/// vocab.set_stop_words(["the"])?;
/// let lex = vocab.get_str("The")?;
/// assert!(lex.is_stop());
/// assert!(lex.is_title());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Vocab {
    strings: Arc<StringStore>,
    lexemes: RwLock<LexemeTable>,
    morphology: Morphology,
    lookups: RwLock<Lookups>,
    lex_attr_getters: LexAttrGetters,
    stop_words: RwLock<BTreeSet<String>>,
    extensions: RwLock<ExtensionRegistry>,
    vectors: Arc<RwLock<Vectors>>,
    writing_system: WritingSystem,
    oov_prob: f32,
    lang: String,
}

impl Default for Vocab {
    fn default() -> Self {
        Self::new()
    }
}

impl Vocab {
    /// Create a new language-neutral `Vocab` with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(VocabOptions::default())
    }

    /// Create a `Vocab` using explicit [`VocabOptions`].
    #[must_use]
    pub fn with_options(options: VocabOptions) -> Self {
        let strings = match options.strings {
            Some(s) => s,
            None => Arc::new(StringStore::new()),
        };
        let morphology = Morphology::new(Arc::clone(&strings));
        let lookups = match options.lookups {
            Some(l) => l,
            None => Lookups::new(),
        };
        let lex_attr_getters = match options.lex_attr_getters {
            Some(g) => g,
            None => LexAttrGetters::new(),
        };
        let normalized_stops: BTreeSet<String> = options
            .stop_words
            .into_iter()
            .map(|w| w.to_lowercase())
            .collect();
        let vectors = match (options.vectors, options.vectors_name) {
            (Some(v), _) => v,
            (None, Some(name)) => Vectors::with_name(name),
            (None, None) => Vectors::new(),
        };

        Self {
            strings,
            lexemes: RwLock::new(LexemeTable::default()),
            morphology,
            lookups: RwLock::new(lookups),
            lex_attr_getters,
            stop_words: RwLock::new(normalized_stops),
            extensions: RwLock::new(ExtensionRegistry::new()),
            vectors: Arc::new(RwLock::new(vectors)),
            writing_system: options.writing_system,
            oov_prob: options.oov_prob,
            lang: options.lang,
        }
    }

    fn read_lexemes(&self) -> Result<RwLockReadGuard<'_, LexemeTable>> {
        self.lexemes
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Vocab lexemes read lock poisoned")))
    }

    fn write_lexemes(&self) -> Result<RwLockWriteGuard<'_, LexemeTable>> {
        self.lexemes
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Vocab lexemes write lock poisoned")))
    }

    fn read_lookups(&self) -> Result<RwLockReadGuard<'_, Lookups>> {
        self.lookups
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Vocab lookups read lock poisoned")))
    }

    fn write_lookups(&self) -> Result<RwLockWriteGuard<'_, Lookups>> {
        self.lookups
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Vocab lookups write lock poisoned")))
    }

    fn read_stop_words(&self) -> Result<RwLockReadGuard<'_, BTreeSet<String>>> {
        self.stop_words
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Vocab stop_words read lock poisoned")))
    }

    fn write_stop_words(&self) -> Result<RwLockWriteGuard<'_, BTreeSet<String>>> {
        self.stop_words
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Vocab stop_words write lock poisoned")))
    }

    fn read_extensions(&self) -> Result<RwLockReadGuard<'_, ExtensionRegistry>> {
        self.extensions
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Vocab extensions read lock poisoned")))
    }

    fn write_extensions(&self) -> Result<RwLockWriteGuard<'_, ExtensionRegistry>> {
        self.extensions
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Vocab extensions write lock poisoned")))
    }

    fn read_vectors(&self) -> Result<RwLockReadGuard<'_, Vectors>> {
        self.vectors
            .read()
            .map_err(|_| SpacyError::Internal(String::from("Vocab vectors read lock poisoned")))
    }

    fn write_vectors(&self) -> Result<RwLockWriteGuard<'_, Vectors>> {
        self.vectors
            .write()
            .map_err(|_| SpacyError::Internal(String::from("Vocab vectors write lock poisoned")))
    }

    /// Register a custom extension attribute for `target` under this vocabulary's registry.
    pub fn set_extension(
        &self,
        target: ExtensionTarget,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        let mut guard = self.write_extensions()?;
        guard.set_extension(target, name, spec, force)
    }

    /// Retrieve a cloned [`ExtensionSpec`] for `(target, name)`, releasing the read lock immediately.
    pub fn get_extension(&self, target: ExtensionTarget, name: &str) -> Result<ExtensionSpec> {
        let guard = self.read_extensions()?;
        guard.get_extension(target, name)
    }

    pub(crate) fn get_extension_for_set(
        &self,
        target: ExtensionTarget,
        name: &str,
    ) -> Result<ExtensionSpec> {
        let guard = self.read_extensions()?;
        guard.get_extension_for_set(target, name)
    }

    /// Return `true` if an extension named `name` is registered for `target`.
    pub fn has_extension(&self, target: ExtensionTarget, name: &str) -> Result<bool> {
        let guard = self.read_extensions()?;
        Ok(guard.has_extension(target, name))
    }

    /// Remove a registered extension for `(target, name)` without deleting `Doc::user_data`.
    pub fn remove_extension(&self, target: ExtensionTarget, name: &str) -> Result<ExtensionSpec> {
        let mut guard = self.write_extensions()?;
        guard.remove_extension(target, name)
    }

    /// Register a custom extension on `Doc` instances sharing this vocabulary.
    pub fn set_doc_extension(
        &self,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        self.set_extension(ExtensionTarget::Doc, name, spec, force)
    }

    /// Return `true` if a `Doc` extension named `name` is registered.
    pub fn has_doc_extension(&self, name: &str) -> Result<bool> {
        self.has_extension(ExtensionTarget::Doc, name)
    }

    /// Remove a registered `Doc` extension.
    pub fn remove_doc_extension(&self, name: &str) -> Result<ExtensionSpec> {
        self.remove_extension(ExtensionTarget::Doc, name)
    }

    /// Register a custom extension on `Token` views sharing this vocabulary.
    pub fn set_token_extension(
        &self,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        self.set_extension(ExtensionTarget::Token, name, spec, force)
    }

    /// Return `true` if a `Token` extension named `name` is registered.
    pub fn has_token_extension(&self, name: &str) -> Result<bool> {
        self.has_extension(ExtensionTarget::Token, name)
    }

    /// Remove a registered `Token` extension.
    pub fn remove_token_extension(&self, name: &str) -> Result<ExtensionSpec> {
        self.remove_extension(ExtensionTarget::Token, name)
    }

    /// Register a custom extension on `Span` views sharing this vocabulary.
    pub fn set_span_extension(
        &self,
        name: impl Into<String>,
        spec: ExtensionSpec,
        force: bool,
    ) -> Result<()> {
        self.set_extension(ExtensionTarget::Span, name, spec, force)
    }

    /// Return `true` if a `Span` extension named `name` is registered.
    pub fn has_span_extension(&self, name: &str) -> Result<bool> {
        self.has_extension(ExtensionTarget::Span, name)
    }

    /// Remove a registered `Span` extension.
    pub fn remove_span_extension(&self, name: &str) -> Result<ExtensionSpec> {
        self.remove_extension(ExtensionTarget::Span, name)
    }

    /// Return a reference to the shared [`StringStore`].
    #[must_use]
    pub const fn strings(&self) -> &Arc<StringStore> {
        &self.strings
    }

    /// Return a reference to the [`Morphology`] table sharing this vocabulary's [`StringStore`].
    #[must_use]
    pub const fn morphology(&self) -> &Morphology {
        &self.morphology
    }

    /// Borrow the [`Lookups`] container under a shared read lock for the duration of `f`.
    pub fn with_lookups<R>(&self, f: impl FnOnce(&Lookups) -> R) -> Result<R> {
        let guard = self.read_lookups()?;
        Ok(f(&guard))
    }

    /// Borrow the [`Lookups`] container under an exclusive write lock for the duration of `f`.
    pub fn with_lookups_mut<R>(&self, f: impl FnOnce(&mut Lookups) -> R) -> Result<R> {
        let mut guard = self.write_lookups()?;
        Ok(f(&mut guard))
    }

    /// Borrow the [`Vectors`] table under a shared read lock for the duration of `f`.
    pub fn with_vectors<R>(&self, f: impl FnOnce(&Vectors) -> R) -> Result<R> {
        let guard = self.read_vectors()?;
        Ok(f(&guard))
    }

    /// Borrow the [`Vectors`] table under an exclusive write lock for the duration of `f`.
    pub fn with_vectors_mut<R>(&self, f: impl FnOnce(&mut Vectors) -> R) -> Result<R> {
        let mut guard = self.write_vectors()?;
        Ok(f(&mut guard))
    }

    /// Replace the vocabulary's [`Vectors`] table atomically under its independent write lock.
    pub fn set_vectors(&self, vectors: Vectors) -> Result<()> {
        let mut guard = self.write_vectors()?;
        *guard = vectors;
        Ok(())
    }

    /// Return the vector dimensionality (`vectors.width()`).
    pub fn vectors_length(&self) -> Result<usize> {
        let guard = self.read_vectors()?;
        Ok(guard.width())
    }

    /// Return total scalar element count in the vector table (`vectors.size()`).
    pub fn vectors_size(&self) -> Result<usize> {
        let guard = self.read_vectors()?;
        Ok(guard.size())
    }

    /// Reset the vector table to a fresh zero-filled `Default`-mode table of shape `(rows, width)`.
    pub fn reset_vectors(&self, rows: usize, width: usize) -> Result<()> {
        let fresh = Vectors::with_shape(rows, width)?;
        self.set_vectors(fresh)
    }

    /// Check whether `orth_id` has an entry in the vocabulary's vector table.
    pub fn has_vector(&self, orth_id: HashId) -> Result<bool> {
        let (mode, attr) = {
            let guard = self.read_vectors()?;
            (guard.mode(), guard.attr())
        };
        if mode == crate::vectors::VectorsMode::Floret {
            return Ok(true);
        }
        let lookup_key = self.resolve_vector_attr_key(orth_id, attr)?;
        let guard = self.read_vectors()?;
        Ok(guard.contains_key(lookup_key))
    }

    /// Check whether string `word` has an entry in the vocabulary's vector table.
    pub fn has_vector_str(&self, word: &str) -> Result<bool> {
        let orth_id = self.strings.as_int(word);
        self.has_vector(orth_id)
    }

    /// Retrieve the vector for `orth_id`, returning a zero vector of length `vectors_length()` if OOV.
    pub fn get_vector(&self, orth_id: HashId) -> Result<Vec<f32>> {
        let (mode, attr, width) = {
            let guard = self.read_vectors()?;
            (guard.mode(), guard.attr(), guard.width())
        };
        let lookup_key = self.resolve_vector_attr_key(orth_id, attr)?;
        if mode == crate::vectors::VectorsMode::Floret {
            if lookup_key == 0 {
                return Ok(vec![0.0_f32; width]);
            }
            let text = match self.strings.get(lookup_key) {
                Ok(s) => s,
                Err(_) => return Ok(vec![0.0_f32; width]),
            };
            let guard = self.read_vectors()?;
            return guard.get_floret_str(&text);
        }
        let guard = self.read_vectors()?;
        match guard.get(lookup_key) {
            Ok(slice) => Ok(slice.to_vec()),
            Err(_) => Ok(vec![0.0_f32; guard.width()]),
        }
    }

    /// Retrieve the vector for string `word`, returning a zero vector of length `vectors_length()` if OOV.
    pub fn get_vector_str(&self, word: &str) -> Result<Vec<f32>> {
        if word.is_empty() {
            return Ok(vec![0.0_f32; self.vectors_length()?]);
        }
        let (mode, attr) = {
            let guard = self.read_vectors()?;
            (guard.mode(), guard.attr())
        };
        if mode == crate::vectors::VectorsMode::Floret && attr == AttrId::Orth {
            let guard = self.read_vectors()?;
            return guard.get_floret_str(word);
        }
        let orth_id = self.strings.add(word)?;
        self.get_vector(orth_id)
    }

    /// Assign `vector` to `orth_id`, auto-growing the vector table if full (matching spaCy's `Vocab.set_vector`).
    ///
    /// Acquires `vectors` and `lexemes` locks strictly sequentially to prevent deadlocks.
    pub fn set_vector(&self, orth_id: HashId, vector: &[f32]) -> Result<()> {
        let attr = {
            let guard = self.read_vectors()?;
            guard.attr()
        };
        let lookup_key = self.resolve_vector_attr_key(orth_id, attr)?;

        let assigned_row = {
            let mut guard = self.write_vectors()?;
            if guard.mode() == crate::vectors::VectorsMode::Default
                && guard.is_full()
                && !guard.contains_key(lookup_key)
            {
                let cur_rows = guard.len();
                let grown = ((cur_rows as f64) * 1.3) as usize;
                let new_rows = grown.max(100);
                let new_width = if guard.width() == 0 {
                    vector.len()
                } else {
                    guard.width()
                };
                guard.resize(new_rows, new_width)?;
            }
            let row = guard.add(lookup_key, vector)?;
            if guard.mode() == crate::vectors::VectorsMode::Default {
                Some(row)
            } else {
                None
            }
        };

        if let Some(row) = assigned_row
            && orth_id != 0
            && self.strings.contains_id(orth_id)?
        {
            self.update_lexeme(orth_id, |data| {
                data.id = row as u64;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Intern `word` and assign `vector` in the vocabulary's vector table.
    pub fn set_vector_str(&self, word: &str, vector: &[f32]) -> Result<()> {
        let orth_id = self.strings.add(word)?;
        self.set_vector(orth_id, vector)
    }

    fn resolve_vector_attr_key(&self, orth_id: HashId, attr: AttrId) -> Result<HashId> {
        if attr == AttrId::Orth || orth_id == 0 {
            return Ok(orth_id);
        }
        let lex = match self.get_lexeme_data_id(orth_id) {
            Ok(d) => d,
            Err(_) => return Ok(orth_id),
        };
        let key = match attr {
            AttrId::Lower => lex.lower,
            AttrId::Norm => lex.norm,
            AttrId::Shape => lex.shape,
            AttrId::Prefix => lex.prefix,
            AttrId::Suffix => lex.suffix,
            AttrId::Lang => lex.lang,
            _ => lex.orth,
        };
        Ok(key)
    }

    /// Return the configured [`WritingSystem`] metadata.
    #[must_use]
    pub const fn writing_system(&self) -> &WritingSystem {
        &self.writing_system
    }

    /// Return the default out-of-vocabulary log-probability (`oov_prob`).
    #[must_use]
    pub const fn oov_prob(&self) -> f32 {
        self.oov_prob
    }

    /// Return the vocabulary language code string.
    #[must_use]
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Replace the vocabulary's stop word set (normalized to lowercase) and update
    /// `IS_STOP` flags on already cached lexemes.
    pub fn set_stop_words<I, S>(&self, words: I) -> Result<()>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let normalized: BTreeSet<String> = words
            .into_iter()
            .map(|w| w.as_ref().to_lowercase())
            .collect();

        // Update stop_words first without holding lexemes lock.
        {
            let mut stop_guard = self.write_stop_words()?;
            *stop_guard = normalized.clone();
        }

        // Snapshot cached orth IDs, resolve lowercase strings without holding lexemes lock,
        // then apply updated IS_STOP flags in a short write lock.
        let cached_ids: Vec<HashId> = {
            let guard = self.read_lexemes()?;
            guard.order.clone()
        };

        let mut updates: Vec<(HashId, bool)> = Vec::with_capacity(cached_ids.len());
        for orth_id in cached_ids {
            let is_stop = self
                .strings
                .with_str(orth_id, |s| normalized.contains(&s.to_lowercase()))?;
            updates.push((orth_id, is_stop));
        }

        let mut lex_guard = self.write_lexemes()?;
        for (orth_id, is_stop) in updates {
            if let Some(data) = lex_guard.map.get_mut(orth_id) {
                data.set_flag(AttrId::IsStop, is_stop)?;
            }
        }
        Ok(())
    }

    /// Check whether `word` (matched case-insensitively) is registered as a stop word.
    pub fn is_stop_word(&self, word: &str) -> Result<bool> {
        let lowered = word.to_lowercase();
        let guard = self.read_stop_words()?;
        Ok(guard.contains(&lowered))
    }

    /// Retrieve or lazily initialize the flat [`LexemeData`] snapshot for `orth`.
    pub(crate) fn get_lexeme_data_str(&self, orth: &str) -> Result<LexemeData> {
        if orth.is_empty() {
            return Ok(EMPTY_LEXEME);
        }
        let orth_id = get_string_id(orth);
        {
            let guard = self.read_lexemes()?;
            if let Some(&data) = guard.map.get(orth_id) {
                return Ok(data);
            }
        }
        let built = self.build_lexeme_data(orth)?;
        self.insert_or_get_lexeme(built.orth, built)
    }

    /// Retrieve or lazily initialize the flat [`LexemeData`] snapshot for `orth_id`.
    pub(crate) fn get_lexeme_data_id(&self, orth_id: HashId) -> Result<LexemeData> {
        if orth_id == 0 {
            return Ok(EMPTY_LEXEME);
        }
        {
            let guard = self.read_lexemes()?;
            if let Some(&data) = guard.map.get(orth_id) {
                return Ok(data);
            }
        }
        let text = self.strings.get(orth_id)?;
        let built = self.build_lexeme_data(&text)?;
        self.insert_or_get_lexeme(built.orth, built)
    }

    /// Retrieve a batch of [`LexemeData`] snapshots while acquiring the `lexemes` read lock
    /// at most once when all words are already warmed up in the cache (zero nested locks on misses).
    pub(crate) fn get_lexeme_data_batch<S: AsRef<str>>(
        &self,
        words: &[S],
    ) -> Result<Vec<LexemeData>> {
        let mut out = vec![EMPTY_LEXEME; words.len()];
        let mut misses: Vec<usize> = Vec::new();

        {
            let guard = self.read_lexemes()?;
            for (i, word) in words.iter().enumerate() {
                let s = word.as_ref();
                if s.is_empty() {
                    continue;
                }
                let orth_id = get_string_id(s);
                if let Some(&data) = guard.map.get(orth_id) {
                    out[i] = data;
                } else {
                    misses.push(i);
                }
            }
        }

        if misses.is_empty() {
            return Ok(out);
        }

        // Compute missing lexemes completely unlocked (DQ-39), then insert under a single brief write lock.
        let mut built_entries: Vec<(usize, LexemeData)> = Vec::with_capacity(misses.len());
        for idx in misses {
            let built = self.build_lexeme_data(words[idx].as_ref())?;
            built_entries.push((idx, built));
        }

        let mut guard = self.write_lexemes()?;
        for (idx, candidate) in built_entries {
            if let Some(&existing) = guard.map.get(candidate.orth) {
                out[idx] = existing;
            } else {
                guard.map.insert(candidate.orth, candidate);
                guard.order.push(candidate.orth);
                out[idx] = candidate;
            }
        }
        Ok(out)
    }

    /// Retrieve or lazily initialize the [`Lexeme`] for `orth`.
    ///
    /// Empty strings return an empty [`Lexeme`] snapshot without inserting into the cache.
    pub fn get_str(&self, orth: &str) -> Result<Lexeme> {
        let data = self.get_lexeme_data_str(orth)?;
        Ok(Lexeme::with_vectors(
            data,
            Arc::clone(&self.strings),
            Arc::clone(&self.vectors),
        ))
    }

    /// Retrieve or lazily initialize the [`Lexeme`] for `orth_id`.
    ///
    /// Returns an empty [`Lexeme`] for `0`. Returns [`SpacyError::Domain`] (`E018`)
    /// if `orth_id` is not registered in the underlying [`StringStore`].
    pub fn get_id(&self, orth_id: HashId) -> Result<Lexeme> {
        let data = self.get_lexeme_data_id(orth_id)?;
        Ok(Lexeme::with_vectors(
            data,
            Arc::clone(&self.strings),
            Arc::clone(&self.vectors),
        ))
    }

    fn build_lexeme_data(&self, text: &str) -> Result<LexemeData> {
        let orth = self.strings.add(text)?;
        let length = text.chars().count() as u64;

        let lower_str = match self.lex_attr_getters.compute_str(AttrId::Lower, text) {
            Some(v) => v,
            None => text.to_lowercase(),
        };
        let norm_str = match self.lex_attr_getters.compute_str(AttrId::Norm, text) {
            Some(v) => v,
            None => lower_str.clone(),
        };

        let lower = self.strings.add(&lower_str)?;
        let norm = self.strings.add(&norm_str)?;
        let shape = match self.lex_attr_getters.compute_str(AttrId::Shape, text) {
            Some(v) => self.strings.add(&v)?,
            None => 0,
        };
        let prefix = match self.lex_attr_getters.compute_str(AttrId::Prefix, text) {
            Some(v) => self.strings.add(&v)?,
            None => 0,
        };
        let suffix = match self.lex_attr_getters.compute_str(AttrId::Suffix, text) {
            Some(v) => self.strings.add(&v)?,
            None => 0,
        };
        let lang = if self.lang.is_empty() {
            0
        } else {
            self.strings.add(&self.lang)?
        };

        let mut data = LexemeData {
            flags: 0,
            id: OOV_RANK,
            length,
            orth,
            lower,
            norm,
            shape,
            prefix,
            suffix,
            lang,
            prob: self.oov_prob,
            sentiment: 0.0,
            l2_norm: 0.0,
        };

        for (attr, getter) in self.lex_attr_getters.bool_getters() {
            if getter(text) {
                data.set_flag(attr, true)?;
            }
        }

        // Apply stop_words membership unless a custom IsStop getter explicitly overrode it.
        if self
            .lex_attr_getters
            .compute_bool(AttrId::IsStop, text)
            .is_none()
        {
            let is_stop = {
                let stop_guard = self.read_stop_words()?;
                stop_guard.contains(&lower_str)
            };
            if is_stop {
                data.set_flag(AttrId::IsStop, true)?;
            }
        }

        Ok(data)
    }

    fn insert_or_get_lexeme(&self, orth_id: HashId, candidate: LexemeData) -> Result<LexemeData> {
        let mut guard = self.write_lexemes()?;
        if let Some(&existing) = guard.map.get(orth_id) {
            return Ok(existing);
        }
        guard.map.insert(orth_id, candidate);
        guard.order.push(orth_id);
        Ok(candidate)
    }

    /// Return `true` if a lexeme for `orth` is currently cached in the vocabulary.
    pub fn contains_str(&self, orth: &str) -> Result<bool> {
        let id = self.strings.as_int(orth);
        self.contains_id(id)
    }

    /// Return `true` if a lexeme for `orth_id` is currently cached in the vocabulary.
    pub fn contains_id(&self, orth_id: HashId) -> Result<bool> {
        let guard = self.read_lexemes()?;
        Ok(guard.map.contains_key(orth_id))
    }

    /// Return the number of cached lexemes currently stored in this vocabulary.
    pub fn len(&self) -> Result<usize> {
        let guard = self.read_lexemes()?;
        Ok(guard.order.len())
    }

    /// Return `true` if no lexemes are currently cached in this vocabulary.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Return deterministic snapshots of all cached lexemes in insertion order.
    pub fn lexemes(&self) -> Result<Vec<Lexeme>> {
        let guard = self.read_lexemes()?;
        let mut out = Vec::with_capacity(guard.order.len());
        for &id in &guard.order {
            if let Some(&data) = guard.map.get(id) {
                out.push(Lexeme::with_vectors(
                    data,
                    Arc::clone(&self.strings),
                    Arc::clone(&self.vectors),
                ));
            }
        }
        Ok(out)
    }

    /// Update a boolean lexical flag on the lexeme identified by `orth_id`.
    ///
    /// Lazily initializes the lexeme if `orth_id` exists in [`StringStore`]. Returns
    /// [`SpacyError::InvalidInput`] for `orth_id == 0` or non-flag attributes, and
    /// `E018` if `orth_id` is unknown to [`StringStore`].
    pub fn set_lexeme_flag(&self, orth_id: HashId, attr: AttrId, value: bool) -> Result<()> {
        self.update_lexeme(orth_id, |data| data.set_flag(attr, value))
    }

    /// Update the smoothed log-probability (`prob`) of the lexeme identified by `orth_id`.
    pub fn set_lexeme_prob(&self, orth_id: HashId, prob: f32) -> Result<()> {
        self.update_lexeme(orth_id, |data| {
            data.prob = prob;
            Ok(())
        })
    }

    /// Apply an explicit in-place mutation closure to the cached [`LexemeData`] for `orth_id`.
    ///
    /// Lazily initializes the lexeme first (without nested locks) if `orth_id` is registered
    /// in [`StringStore`]. Returns [`SpacyError::InvalidInput`] for `orth_id == 0` and `E018`
    /// if `orth_id` is not registered.
    pub fn update_lexeme(
        &self,
        orth_id: HashId,
        f: impl FnOnce(&mut LexemeData) -> Result<()>,
    ) -> Result<()> {
        if orth_id == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "cannot mutate EMPTY_LEXEME (orth_id 0)",
            )));
        }

        // Ensure the lexeme is materialized before acquiring the write lock.
        if !self.contains_id(orth_id)? {
            let _lex = self.get_id(orth_id)?;
        }

        let mut guard = self.write_lexemes()?;
        let Some(data) = guard.map.get_mut(orth_id) else {
            return Err(SpacyError::domain(
                "E018",
                format!(
                    "Can't retrieve string for hash '{orth_id}'. This usually refers to an issue with the `Vocab` or `StringStore`."
                ),
            ));
        };
        f(data)
    }

    fn clear_lexeme_cache(&self) -> Result<()> {
        let mut guard = self.write_lexemes()?;
        guard.map.clear();
        guard.order.clear();
        Ok(())
    }

    /// Serialize vocabulary components (`"strings"`, `"lookups"`, `"vectors"`) to a MessagePack bundle.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("strings", Box::new(|| self.strings.to_bytes()));
        getters.insert(
            "lookups",
            Box::new(|| {
                let guard = self.read_lookups()?;
                guard.to_bytes()
            }),
        );
        getters.insert(
            "vectors",
            Box::new(|| {
                let guard = self.read_vectors()?;
                guard.to_bytes_with_strings(None, &["strings"])
            }),
        );
        to_bytes_map(&getters, exclude)
    }

    /// Load vocabulary components (`"strings"`, `"lookups"`, `"vectors"`) from a MessagePack bundle
    /// and clear the cached lexeme table afterwards.
    pub fn from_bytes(&self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
        setters.insert("strings", Box::new(|b| self.strings.from_bytes(b)));
        setters.insert(
            "lookups",
            Box::new(|b| {
                let mut guard = self.write_lookups()?;
                guard.from_bytes(b)
            }),
        );
        setters.insert(
            "vectors",
            Box::new(|b| {
                let mut guard = self.write_vectors()?;
                guard.from_bytes_with_strings(b, None, &["strings"])
            }),
        );
        from_bytes_map(bytes, &mut setters, exclude)?;
        self.clear_lexeme_cache()
    }

    /// Persist vocabulary components (`strings.json`, `lookups.bin`, `vectors`, `key2row`, `vectors.cfg`) into `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        let root = ensure_path(path);
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert("strings.json", Box::new(|p| self.strings.to_disk(p)));
        writers.insert(
            "lookups.bin",
            Box::new(|p| {
                let guard = self.read_lookups()?;
                let bytes = guard.to_bytes()?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        writers.insert(
            "vectors",
            Box::new(|p| {
                let parent = p.parent().unwrap_or(root.as_path());
                let guard = self.read_vectors()?;
                guard.to_disk_with_strings(parent, None, &["strings"])
            }),
        );
        to_disk_dir(&root, &writers, exclude)
    }

    /// Load vocabulary components (`strings.json`, `lookups.bin`, `vectors`, `key2row`, `vectors.cfg`) from `path`
    /// and clear the cached lexeme table afterwards.
    pub fn from_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        let root = ensure_path(path);
        let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
        readers.insert("strings.json", Box::new(|p| self.strings.from_disk(p)));
        readers.insert(
            "lookups.bin",
            Box::new(|p| {
                let parent = p.parent().unwrap_or(root.as_path());
                let mut guard = self.write_lookups()?;
                guard.from_disk(parent)
            }),
        );
        readers.insert(
            "vectors",
            Box::new(|p| {
                let parent = p.parent().unwrap_or(root.as_path());
                let mut guard = self.write_vectors()?;
                guard.from_disk_with_strings(parent, None, &["strings"])
            }),
        );
        from_disk_dir(&root, &mut readers, exclude)?;
        self.clear_lexeme_cache()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookups::LookupValue;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_core_vocab_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        dir
    }

    #[test]
    fn vocab_and_writing_system_are_send_and_sync() {
        assert_send_sync::<Vocab>();
        assert_send_sync::<WritingSystem>();
        assert_send_sync::<VocabOptions>();
    }

    #[test]
    fn vocab_lazy_lexeme_creation_attributes_and_get_id_paths() {
        let mut stop_words = BTreeSet::new();
        stop_words.insert(String::from("the"));
        let vocab = Vocab::with_options(VocabOptions {
            stop_words,
            lang: String::from("en"),
            ..VocabOptions::default()
        });

        assert_eq!(vocab.writing_system().direction, "ltr");
        assert!(vocab.writing_system().has_case);
        assert!(vocab.writing_system().has_letters);
        assert_eq!(vocab.oov_prob(), -20.0);
        assert_eq!(vocab.lang(), "en");
        assert!(vocab.is_empty().unwrap());

        // Empty string / 0 returns EMPTY_LEXEME without caching.
        let empty = vocab.get_str("").unwrap();
        assert_eq!(empty.orth(), 0);
        assert!(empty.is_empty());
        assert!(empty.is_oov());
        assert_eq!(vocab.len().unwrap(), 0);
        assert_eq!(vocab.get_id(0).unwrap().orth(), 0);

        // Regular token lazy initialization.
        let lex = vocab.get_str("Apple").unwrap();
        assert_eq!(lex.orth_().unwrap().as_ref(), "Apple");
        assert_eq!(lex.lower_().unwrap().as_ref(), "apple");
        assert_eq!(lex.norm_().unwrap().as_ref(), "apple");
        assert_eq!(lex.shape_().unwrap().as_ref(), "Xxxxx");
        assert_eq!(lex.prefix_().unwrap().as_ref(), "A");
        assert_eq!(lex.suffix_().unwrap().as_ref(), "ple");
        assert_eq!(lex.lang_().unwrap().as_ref(), "en");
        assert_eq!(lex.len(), 5);
        assert_eq!(lex.prob(), -20.0);
        assert!(lex.is_alpha());
        assert!(lex.is_ascii());
        assert!(lex.is_title());
        assert!(!lex.is_stop());
        assert!(lex.is_oov());

        let stop_lex = vocab.get_str("The").unwrap();
        assert!(stop_lex.is_stop());
        assert!(vocab.is_stop_word("THE").unwrap());

        // get_id on a string present in StringStore lazily constructs a Lexeme.
        let pear_id = vocab.strings().add("pear").unwrap();
        assert!(!vocab.contains_id(pear_id).unwrap());
        let pear = vocab.get_id(pear_id).unwrap();
        assert_eq!(pear.orth_().unwrap().as_ref(), "pear");
        assert!(vocab.contains_id(pear_id).unwrap());

        // Unregistered ID propagates E018.
        let err = vocab.get_id(123_456_789).unwrap_err();
        assert_eq!(err.code(), Some("E018"));
    }

    #[test]
    fn vocab_explicit_updates_and_custom_getters() {
        let getters = LexAttrGetters::new()
            .with_str_getter(AttrId::Norm, |s| format!("norm:{s}"))
            .unwrap()
            .with_bool_getter(AttrId::Flag19, |s| s.starts_with('@'))
            .unwrap();
        let vocab = Vocab::with_options(VocabOptions {
            lex_attr_getters: Some(getters),
            ..VocabOptions::default()
        });

        let handle = vocab.get_str("@spacy").unwrap();
        assert_eq!(handle.norm_().unwrap().as_ref(), "norm:@spacy");
        assert!(handle.check_flag(AttrId::Flag19));

        vocab
            .set_lexeme_flag(handle.orth(), AttrId::IsStop, true)
            .unwrap();
        vocab.set_lexeme_prob(handle.orth(), -3.5).unwrap();
        vocab
            .update_lexeme(handle.orth(), |data| {
                data.sentiment = 0.75;
                Ok(())
            })
            .unwrap();

        let refreshed = vocab.get_id(handle.orth()).unwrap();
        assert!(refreshed.is_stop());
        assert_eq!(refreshed.prob(), -3.5);
        assert_eq!(refreshed.sentiment(), 0.75);

        vocab.set_stop_words(["@spacy"]).unwrap();
        assert!(vocab.get_str("@spacy").unwrap().is_stop());
        vocab.set_stop_words::<[&str; 0], &str>([]).unwrap();
        assert!(!vocab.get_str("@spacy").unwrap().is_stop());
    }

    #[test]
    fn vocab_bytes_and_disk_roundtrip_with_exclude_and_cache_reset() {
        let vocab = Vocab::with_options(VocabOptions {
            vectors_name: Some(String::from("empty_vecs")),
            ..VocabOptions::default()
        });
        let _ = vocab.get_str("hello").unwrap();
        let _ = vocab.get_str("world").unwrap();
        vocab
            .with_lookups_mut(|l| {
                let tbl = l.add_table("lemma_lookup").unwrap();
                tbl.set("cats", LookupValue::String(String::from("cat")));
            })
            .unwrap();
        assert_eq!(vocab.len().unwrap(), 2);

        // Full to_bytes / from_bytes roundtrip succeeds even without excluding vectors.
        let bytes = vocab.to_bytes(&[]).unwrap();
        let restored = Vocab::new();
        let _ = restored.get_str("stale_cached").unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.len().unwrap(), 0); // Cache reset after deserialization.
        assert!(restored.strings().contains_str("hello").unwrap());
        assert!(restored.strings().contains_str("stale_cached").unwrap());
        restored
            .with_lookups(|l| {
                assert_eq!(
                    l.get_table("lemma_lookup").unwrap().get("cats"),
                    Some(&LookupValue::String(String::from("cat")))
                );
            })
            .unwrap();

        // Exclude lookups during to_disk / from_disk; also verify non-empty vectors roundtrip.
        vocab.set_vector_str("hello", &[1.0, 2.0, 3.0]).unwrap();
        vocab.set_vector_str("world", &[0.0, 4.0, 0.0]).unwrap();
        assert_eq!(vocab.vectors_length().unwrap(), 3);
        assert!(vocab.has_vector_str("hello").unwrap());
        assert_eq!(vocab.get_vector_str("hello").unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(vocab.get_vector_str("oov").unwrap(), vec![0.0, 0.0, 0.0]);

        let vec_bytes = vocab.to_bytes(&[]).unwrap();
        let restored_vecs = Vocab::new();
        restored_vecs.from_bytes(&vec_bytes, &[]).unwrap();
        assert_eq!(
            restored_vecs.get_vector_str("hello").unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            restored_vecs.get_vector_str("world").unwrap(),
            vec![0.0, 4.0, 0.0]
        );

        let dir = temp_dir("disk");
        vocab.to_disk(&dir, &["lookups"]).unwrap();
        assert!(dir.join("strings.json").is_file());
        assert!(!dir.join("lookups.bin").exists());
        assert!(dir.join("vectors.cfg").is_file());
        assert!(dir.join("vectors").is_file());
        assert!(dir.join("key2row").is_file());

        let from_disk = Vocab::new();
        from_disk.from_disk(&dir, &[]).unwrap();
        assert!(from_disk.strings().contains_str("world").unwrap());
        assert_eq!(
            from_disk.get_vector_str("hello").unwrap(),
            vec![1.0, 2.0, 3.0]
        );
        assert_eq!(
            from_disk.get_vector_str("world").unwrap(),
            vec![0.0, 4.0, 0.0]
        );
        from_disk
            .with_lookups(|l| {
                assert!(l.is_empty());
            })
            .unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn multithreaded_vocab_stress_without_deadlocks() {
        let vocab = Arc::new(Vocab::new());
        vocab.set_stop_words(["the", "and", "of"]).unwrap();

        std::thread::scope(|scope| {
            for t in 0..8usize {
                let v = Arc::clone(&vocab);
                scope.spawn(move || {
                    for i in 0..80usize {
                        let shared = format!("word_{i}");
                        let unique = format!("t{t}_tok_{i}");
                        let lex_s = v.get_str(&shared).unwrap();
                        let lex_u = v.get_str(&unique).unwrap();
                        assert_eq!(v.get_id(lex_s.orth()).unwrap().orth(), lex_s.orth());
                        v.set_lexeme_flag(lex_u.orth(), AttrId::Flag20, i % 2 == 0)
                            .unwrap();
                        let m_id = v.morphology().add("Number=Sing|Case=Nom").unwrap();
                        assert_eq!(
                            v.morphology().get_by_key(m_id, "Case").unwrap().as_deref(),
                            Some("Nom")
                        );
                    }
                });
            }
        });

        assert_eq!(vocab.len().unwrap(), 80 + 8 * 80);
        assert_eq!(vocab.lexemes().unwrap().len(), 80 + 8 * 80);
    }
}
