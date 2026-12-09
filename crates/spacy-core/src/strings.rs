//! Thread-safe bidirectional string interning store matching Python spaCy's `StringStore`.

use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::map::PreshMap;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads, read_json, write_json};

use crate::symbols;
use crate::typedefs::HashId;
use crate::util::ensure_path;

// DD:DQ-32 — Implement thread-safe StringStore using std::sync::RwLock, PreshMap<Arc<str>>, and with_str.
// DD:DQ-33 — Hash via spacy_infra::hash::hash_string, reject hash collisions, and raise domain E018 on missing IDs.
// DD:DQ-34 — Maintain deterministic insertion order (Vec<HashId>), MessagePack to_bytes, and JSON to_disk.

/// Compute the raw 64-bit spaCy string hash (`MurmurHash2 64A` with seed `1`).
///
/// Mirrors `spacy.strings.hash_string`: empty strings are hashed directly without
/// special-casing (`hash_string("") == 0xc6a4_a793_5bd0_64dc`). Use [`get_string_id`]
/// when empty-string (`0`) and reserved symbol (`0..457`) mapping is desired.
#[must_use]
pub fn hash_string(s: &str) -> HashId {
    spacy_infra::hash::hash_string(s)
}

/// Resolve a string into its spaCy integer ID, mapping `""` to `0` and reserved
/// symbols (`0..457`) to their fixed symbol IDs before falling back to [`hash_string`].
#[must_use]
pub fn get_string_id(s: &str) -> HashId {
    if s.is_empty() {
        return 0;
    }
    if let Some(sym_id) = symbols::id_from_name(s) {
        return sym_id;
    }
    hash_string(s)
}

#[derive(Debug, Default)]
struct StringStoreInner {
    map: PreshMap<Arc<str>>,
    order: Vec<HashId>,
}

/// Thread-safe bidirectional store mapping UTF-8 strings to 64-bit [`HashId`]s.
///
/// Built-in reserved symbols (`0..457`, including `""` at `0`) are served from a
/// static lookup table without occupying dynamic store entries, so a newly created
/// `StringStore` reports `len() == 0` while still resolving all reserved symbols.
#[derive(Debug, Default)]
pub struct StringStore {
    inner: RwLock<StringStoreInner>,
}

impl StringStore {
    /// Create an empty `StringStore`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a `StringStore` pre-populated with an iterable of strings.
    pub fn from_strings<I, S>(strings: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let store = Self::new();
        for s in strings {
            store.add(s.as_ref())?;
        }
        Ok(store)
    }

    fn read_inner(&self) -> Result<RwLockReadGuard<'_, StringStoreInner>> {
        self.inner
            .read()
            .map_err(|_| SpacyError::Internal(String::from("StringStore read lock poisoned")))
    }

    fn write_inner(&self) -> Result<RwLockWriteGuard<'_, StringStoreInner>> {
        self.inner
            .write()
            .map_err(|_| SpacyError::Internal(String::from("StringStore write lock poisoned")))
    }

    fn missing_hash_error(id: HashId) -> SpacyError {
        SpacyError::domain(
            "E018",
            format!(
                "Can't retrieve string for hash '{id}'. This usually refers to an issue with the `Vocab` or `StringStore`."
            ),
        )
    }

    /// Compute the spaCy integer ID for `s` without inserting it into the store.
    #[must_use]
    pub fn as_int(&self, s: &str) -> HashId {
        get_string_id(s)
    }

    /// Intern `s` idempotently and return its [`HashId`].
    ///
    /// Empty strings return `0` and reserved symbols return their fixed ID without
    /// increasing `len()`. Returns [`SpacyError::Internal`] if a distinct string
    /// collides on the same 64-bit hash.
    pub fn add(&self, s: &str) -> Result<HashId> {
        if s.is_empty() {
            return Ok(0);
        }
        if let Some(sym_id) = symbols::id_from_name(s) {
            return Ok(sym_id);
        }

        let id = hash_string(s);

        // Fast path under shared read lock.
        {
            let guard = self.read_inner()?;
            if let Some(existing) = guard.map.get(id) {
                if existing.as_ref() == s {
                    return Ok(id);
                }
                return Err(SpacyError::Internal(format!(
                    "hash collision in StringStore for id {id}: existing={existing:?}, incoming={s:?}"
                )));
            }
        }

        // Slow path under exclusive write lock with double-check.
        let mut guard = self.write_inner()?;
        if let Some(existing) = guard.map.get(id) {
            if existing.as_ref() == s {
                return Ok(id);
            }
            return Err(SpacyError::Internal(format!(
                "hash collision in StringStore for id {id}: existing={existing:?}, incoming={s:?}"
            )));
        }

        guard.map.insert(id, Arc::from(s));
        guard.order.push(id);
        Ok(id)
    }

    /// Retrieve the string registered under `id` as a cheap [`Arc<str>`] clone.
    ///
    /// Returns [`SpacyError::Domain`] (`E018`) when `id` is not registered.
    pub fn get(&self, id: HashId) -> Result<Arc<str>> {
        if let Some(sym) = symbols::name_from_id(id) {
            return Ok(Arc::from(sym));
        }

        let guard = self.read_inner()?;
        guard
            .map
            .get(id)
            .map(Arc::clone)
            .ok_or_else(|| Self::missing_hash_error(id))
    }

    /// Execute `f` with a borrowed `&str` for `id` without bumping an `Arc` reference count.
    ///
    /// Returns [`SpacyError::Domain`] (`E018`) when `id` is not registered.
    pub fn with_str<R>(&self, id: HashId, f: impl FnOnce(&str) -> R) -> Result<R> {
        if let Some(sym) = symbols::name_from_id(id) {
            return Ok(f(sym));
        }

        let guard = self.read_inner()?;
        let stored = guard
            .map
            .get(id)
            .ok_or_else(|| Self::missing_hash_error(id))?;
        Ok(f(stored.as_ref()))
    }

    /// Check whether `id` is either a reserved symbol (`0..457`) or interned in the store.
    pub fn contains_id(&self, id: HashId) -> Result<bool> {
        if symbols::name_from_id(id).is_some() {
            return Ok(true);
        }
        let guard = self.read_inner()?;
        Ok(guard.map.contains_key(id))
    }

    /// Check whether `s` is `""`, a reserved symbol, or interned in the store.
    pub fn contains_str(&self, s: &str) -> Result<bool> {
        if s.is_empty() || symbols::id_from_name(s).is_some() {
            return Ok(true);
        }
        self.contains_id(hash_string(s))
    }

    /// Return the number of dynamically interned strings (excluding built-in reserved symbols).
    pub fn len(&self) -> Result<usize> {
        let guard = self.read_inner()?;
        Ok(guard.order.len())
    }

    /// Return `true` if no dynamic strings have been interned.
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// Return a deterministic snapshot of all dynamically interned strings in insertion order.
    pub fn strings(&self) -> Result<Vec<Arc<str>>> {
        let guard = self.read_inner()?;
        let mut out = Vec::with_capacity(guard.order.len());
        for &id in &guard.order {
            if let Some(s) = guard.map.get(id) {
                out.push(Arc::clone(s));
            }
        }
        Ok(out)
    }

    /// Serialize dynamically interned strings in insertion order to MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let snapshot = self.strings()?;
        let raw: Vec<&str> = snapshot.iter().map(AsRef::as_ref).collect();
        msgpack_dumps(&raw)
    }

    /// Deserialize MessagePack bytes and merge loaded strings while preserving existing entries.
    pub fn from_bytes(&self, bytes: &[u8]) -> Result<()> {
        let loaded: Vec<String> = msgpack_loads(bytes)?;
        self.merge_loaded_strings(loaded)
    }

    /// Save dynamically interned strings in insertion order to a JSON file path.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = ensure_path(path);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        let snapshot = self.strings()?;
        let raw: Vec<&str> = snapshot.iter().map(AsRef::as_ref).collect();
        write_json(&path, &raw)
    }

    /// Load strings from a JSON file path and merge them while preserving existing entries.
    pub fn from_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = ensure_path(path);
        let loaded: Vec<String> = read_json(&path)?;
        self.merge_loaded_strings(loaded)
    }

    fn merge_loaded_strings(&self, loaded: Vec<String>) -> Result<()> {
        let mut guard = self.write_inner()?;

        // Build the merged state in a staging table so any collision error leaves the store untouched.
        let mut staged = StringStoreInner::default();

        for s in loaded {
            insert_into_inner(&mut staged, &s)?;
        }
        for &id in &guard.order {
            if let Some(existing) = guard.map.get(id) {
                insert_into_inner(&mut staged, existing.as_ref())?;
            }
        }

        *guard = staged;
        Ok(())
    }
}

fn insert_into_inner(inner: &mut StringStoreInner, s: &str) -> Result<HashId> {
    if s.is_empty() {
        return Ok(0);
    }
    if let Some(sym_id) = symbols::id_from_name(s) {
        return Ok(sym_id);
    }
    let id = hash_string(s);
    if let Some(existing) = inner.map.get(id) {
        if existing.as_ref() == s {
            return Ok(id);
        }
        return Err(SpacyError::Internal(format!(
            "hash collision in StringStore for id {id}: existing={existing:?}, incoming={s:?}"
        )));
    }
    inner.map.insert(id, Arc::from(s));
    inner.order.push(id);
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn temp_file(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_core_strings_{label}_{}_{seq}.json",
            std::process::id()
        ))
    }

    #[test]
    fn string_store_is_send_and_sync() {
        assert_send_sync::<StringStore>();
    }

    #[test]
    fn empty_string_reserved_symbols_and_raw_hash_semantics() {
        assert_eq!(hash_string(""), 0xc6a4_a793_5bd0_64dc);
        assert_eq!(get_string_id(""), 0);
        assert_eq!(get_string_id("NOUN"), 92);
        assert_eq!(get_string_id("_"), 456);
        assert_eq!(get_string_id("hello"), hash_string("hello"));

        let store = StringStore::new();
        assert_eq!(store.len().unwrap(), 0);
        assert!(store.is_empty().unwrap());

        assert!(store.contains_id(0).unwrap());
        assert!(store.contains_str("").unwrap());
        assert!(store.contains_id(92).unwrap());
        assert!(store.contains_str("NOUN").unwrap());
        assert_eq!(store.as_int(""), 0);
        assert_eq!(store.as_int("NOUN"), 92);
        assert_eq!(store.add("").unwrap(), 0);
        assert_eq!(store.add("NOUN").unwrap(), 92);
        assert_eq!(store.len().unwrap(), 0);
        assert_eq!(store.get(0).unwrap().as_ref(), "");
        assert_eq!(store.get(92).unwrap().as_ref(), "NOUN");
        assert_eq!(store.with_str(456, |s| s.to_string()).unwrap(), "_");
    }

    #[test]
    fn interning_utf8_idempotency_and_missing_e018() {
        let store =
            StringStore::from_strings(["hello", "안녕하세요", "日本語", "🦀Rust🚀"]).unwrap();
        assert_eq!(store.len().unwrap(), 4);

        let h_hello = store.add("hello").unwrap();
        assert_eq!(h_hello, 0x530a_1bd8_a612_eb4e);
        assert_eq!(store.len().unwrap(), 4);
        assert_eq!(store.get(h_hello).unwrap().as_ref(), "hello");
        assert_eq!(
            store
                .with_str(store.as_int("안녕하세요"), |s| s.chars().count())
                .unwrap(),
            5
        );
        assert!(store.contains_str("🦀Rust🚀").unwrap());
        assert!(!store.contains_str("unseen").unwrap());

        let missing_err = store.get(hash_string("unseen")).unwrap_err();
        assert_eq!(missing_err.code(), Some("E018"));
        assert!(missing_err.to_string().starts_with("[E018]"));
        assert!(!missing_err.to_string().contains("DD:"));
    }

    #[test]
    fn hash_collision_returns_internal_error_without_overwriting() {
        let store = StringStore::new();
        let target_id = hash_string("incoming");
        {
            let mut guard = store.write_inner().unwrap();
            guard.map.insert(target_id, Arc::from("existing_occupant"));
            guard.order.push(target_id);
        }

        let err = store.add("incoming").unwrap_err();
        assert!(matches!(err, SpacyError::Internal(_)));
        assert_eq!(store.get(target_id).unwrap().as_ref(), "existing_occupant");
    }

    #[test]
    fn deterministic_insertion_order_serialization_and_merge() {
        let store = StringStore::from_strings(["zeta", "alpha", "beta"]).unwrap();
        let ordered: Vec<String> = store
            .strings()
            .unwrap()
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(ordered, vec!["zeta", "alpha", "beta"]);

        // MessagePack to_bytes / from_bytes preserves existing entries when merging.
        let bytes = store.to_bytes().unwrap();
        let target = StringStore::from_strings(["existing"]).unwrap();
        target.from_bytes(&bytes).unwrap();
        let merged: Vec<String> = target
            .strings()
            .unwrap()
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(merged, vec!["zeta", "alpha", "beta", "existing"]);

        // JSON file path to_disk / from_disk roundtrip with merge preservation.
        let file = temp_file("rt");
        store.to_disk(&file).unwrap();
        let disk_target = StringStore::from_strings(["keep_me"]).unwrap();
        disk_target.from_disk(&file).unwrap();
        let disk_merged: Vec<String> = disk_target
            .strings()
            .unwrap()
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(disk_merged, vec!["zeta", "alpha", "beta", "keep_me"]);
        fs::remove_file(&file).unwrap();
    }

    #[test]
    fn multithreaded_concurrent_add_get_and_with_str() {
        let store = Arc::new(StringStore::new());
        std::thread::scope(|scope| {
            for t in 0..8usize {
                let s = Arc::clone(&store);
                scope.spawn(move || {
                    for i in 0..100usize {
                        let shared_word = format!("shared_{i}");
                        let private_word = format!("thread_{t}_word_{i}");
                        let h1 = s.add(&shared_word).unwrap();
                        let h2 = s.add(&private_word).unwrap();
                        assert_eq!(s.get(h1).unwrap().as_ref(), shared_word);
                        assert_eq!(s.with_str(h2, str::len).unwrap(), private_word.len());
                    }
                });
            }
        });

        assert_eq!(store.len().unwrap(), 100 + 8 * 100);
    }
}
