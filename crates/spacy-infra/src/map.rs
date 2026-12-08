//! Pre-hashed map, frequency counter, and Bloom filter primitives replacing `preshed`.
//!
//! All structures use external mutability (`&mut self`) with no internal locking
//! and automatically implement `Send + Sync` whenever their value types do.

use std::collections::HashMap;
use std::collections::hash_map::{Iter, IterMut, Keys, Values};
use std::hash::{BuildHasherDefault, Hasher};

use crate::error::{Result, SpacyError};
use crate::hash::hash64;

/// Default number of Kirsch-Mitzenmacher probe positions per key in [`BloomFilter`].
pub const DEFAULT_BLOOM_HASH_COUNT: usize = 7;

const BITS_PER_WORD: usize = u64::BITS as usize;
const BYTES_PER_WORD: usize = size_of::<u64>();
const BLOOM_HEADER_BYTES: usize = BYTES_PER_WORD * 2;
const BLOOM_SECONDARY_SEED_MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic pass-through [`Hasher`] for pre-hashed `u64` keys.
///
/// # Contract
///
/// This hasher is intended exclusively for `u64` keys that are already
/// well-distributed hashes (such as spaCy string IDs). Calling [`Hasher::write_u64`]
/// stores the key directly without re-hashing. If [`Hasher::write`] is invoked
/// with an arbitrary byte slice, it deterministically mixes those bytes via
/// [`hash64`] instead of panicking.
// DD:DQ-12 — Pair std HashMap with a deterministic pass-through hasher for pre-hashed u64 keys.
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityHasher {
    state: u64,
}

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.state = hash64(bytes, self.state);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.state = value;
    }
}

/// Deterministic [`std::hash::BuildHasher`] constructing [`IdentityHasher`] instances.
// DD:DQ-12 — Eliminate RandomState non-determinism for pre-hashed u64 keys.
pub type BuildIdentityHasher = BuildHasherDefault<IdentityHasher>;

/// Hash map keyed by pre-hashed `u64` identifiers without re-hashing overhead.
// DD:DQ-12 — Wrap std::collections::HashMap with BuildIdentityHasher.
// DD:DQ-13 — Provide PreshMap as part of the pure Rust preshed replacement.
// DD:DQ-14 — Preserve external mutability (&mut self) and automatic Send + Sync bounds.
#[derive(Debug, Clone)]
pub struct PreshMap<V> {
    inner: HashMap<u64, V, BuildIdentityHasher>,
}

impl<V> Default for PreshMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> PreshMap<V> {
    /// Create an empty `PreshMap`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: HashMap::with_hasher(BuildIdentityHasher::default()),
        }
    }

    /// Create an empty `PreshMap` with at least the specified capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: HashMap::with_capacity_and_hasher(capacity, BuildIdentityHasher::default()),
        }
    }

    /// Return the number of entries in the map.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Return `true` if the map contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Return `true` if the map contains a value for `key`.
    #[must_use]
    pub fn contains_key(&self, key: u64) -> bool {
        self.inner.contains_key(&key)
    }

    /// Return a shared reference to the value corresponding to `key`.
    #[must_use]
    pub fn get(&self, key: u64) -> Option<&V> {
        self.inner.get(&key)
    }

    /// Return a mutable reference to the value corresponding to `key`.
    #[must_use]
    pub fn get_mut(&mut self, key: u64) -> Option<&mut V> {
        self.inner.get_mut(&key)
    }

    /// Insert a key-value pair into the map, returning the previous value if present.
    pub fn insert(&mut self, key: u64, value: V) -> Option<V> {
        self.inner.insert(key, value)
    }

    /// Remove `key` from the map, returning the stored value if it was present.
    pub fn remove(&mut self, key: u64) -> Option<V> {
        self.inner.remove(&key)
    }

    /// Remove all entries from the map while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Return an iterator visiting all key-value pairs.
    pub fn iter(&self) -> Iter<'_, u64, V> {
        self.inner.iter()
    }

    /// Return a mutable iterator visiting all key-value pairs.
    pub fn iter_mut(&mut self) -> IterMut<'_, u64, V> {
        self.inner.iter_mut()
    }

    /// Return an iterator visiting all keys.
    pub fn keys(&self) -> Keys<'_, u64, V> {
        self.inner.keys()
    }

    /// Return an iterator visiting all values.
    pub fn values(&self) -> Values<'_, u64, V> {
        self.inner.values()
    }
}

/// Signed frequency counter keyed by pre-hashed `u64` identifiers.
// DD:DQ-13 — Implement PreshCounter on top of PreshMap<i64>.
// DD:DQ-14 — Preserve external mutability (&mut self) and automatic Send + Sync bounds.
#[derive(Debug, Default, Clone)]
pub struct PreshCounter {
    counts: PreshMap<i64>,
    total: i64,
}

impl PreshCounter {
    /// Create an empty `PreshCounter`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            counts: PreshMap::new(),
            total: 0,
        }
    }

    /// Create an empty `PreshCounter` with at least the specified key capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            counts: PreshMap::with_capacity(capacity),
            total: 0,
        }
    }

    /// Increment the count for `key` by `value` and return the updated count.
    pub fn inc(&mut self, key: u64, value: i64) -> i64 {
        let updated = match self.counts.get_mut(key) {
            Some(entry) => {
                *entry = entry.wrapping_add(value);
                *entry
            }
            None => {
                self.counts.insert(key, value);
                value
            }
        };
        self.total = self.total.wrapping_add(value);
        updated
    }

    /// Return the current count for `key`, or `0` if `key` has not been recorded.
    #[must_use]
    pub fn get(&self, key: u64) -> i64 {
        self.counts.get(key).copied().unwrap_or(0)
    }

    /// Return the number of distinct keys stored in the counter.
    #[must_use]
    pub fn len(&self) -> usize {
        self.counts.len()
    }

    /// Return `true` if no keys have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// Return the cumulative sum of all recorded increments.
    #[must_use]
    pub fn total(&self) -> i64 {
        self.total
    }

    /// Return an iterator yielding `(key, count)` pairs.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u64, i64)> + '_ {
        self.counts.iter().map(|(&k, &v)| (k, v))
    }
}

/// Compact probabilistic membership filter backed by a packed `Vec<u64>` bit array.
///
/// Probe positions are derived via Kirsch-Mitzenmacher double hashing over
/// [`crate::hash::hash64`] using the configured `seed`.
// DD:DQ-13 — Implement pure Rust BloomFilter backed by Vec<u64> and crate::hash.
// DD:DQ-14 — Preserve external mutability (&mut self) and automatic Send + Sync bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomFilter {
    bits: Vec<u64>,
    bit_len: usize,
    hash_count: usize,
    seed: u64,
}

impl BloomFilter {
    /// Create a new `BloomFilter` with `length` addressable bits and the given `seed`.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `length` is `0`.
    pub fn new(length: usize, seed: u64) -> Result<Self> {
        Self::with_hash_count(length, DEFAULT_BLOOM_HASH_COUNT, seed)
    }

    /// Create a new `BloomFilter` with explicit bit length, hash probe count, and seed.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `length` or `hash_count` is `0`.
    pub fn with_hash_count(length: usize, hash_count: usize, seed: u64) -> Result<Self> {
        if length == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "bloom filter length must be greater than zero",
            )));
        }
        if hash_count == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "bloom filter hash count must be greater than zero",
            )));
        }

        let word_count = length.div_ceil(BITS_PER_WORD);
        Ok(Self {
            bits: vec![0u64; word_count],
            bit_len: length,
            hash_count,
            seed,
        })
    }

    /// Insert `key` into the Bloom filter.
    pub fn add(&mut self, key: u64) {
        let (h1, h2) = self.double_hash(key);
        let modulus = self.bit_len as u64;
        for step in 0..self.hash_count {
            let bit_idx = (h1.wrapping_add((step as u64).wrapping_mul(h2)) % modulus) as usize;
            let word_idx = bit_idx / BITS_PER_WORD;
            let bit_offset = bit_idx % BITS_PER_WORD;
            self.bits[word_idx] |= 1u64 << bit_offset;
        }
    }

    /// Test whether `key` may be a member of the Bloom filter.
    ///
    /// Guarantees zero false negatives for keys previously inserted via [`BloomFilter::add`].
    #[must_use]
    pub fn contains(&self, key: u64) -> bool {
        let (h1, h2) = self.double_hash(key);
        let modulus = self.bit_len as u64;
        for step in 0..self.hash_count {
            let bit_idx = (h1.wrapping_add((step as u64).wrapping_mul(h2)) % modulus) as usize;
            let word_idx = bit_idx / BITS_PER_WORD;
            let bit_offset = bit_idx % BITS_PER_WORD;
            if (self.bits[word_idx] & (1u64 << bit_offset)) == 0 {
                return false;
            }
        }
        true
    }

    /// Return the total number of addressable bits in the filter.
    #[must_use]
    pub fn bit_len(&self) -> usize {
        self.bit_len
    }

    /// Serialize the Bloom filter metadata and packed bit array into deterministic little-endian bytes.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(BLOOM_HEADER_BYTES + self.bits.len() * BYTES_PER_WORD);
        out.extend_from_slice(&(self.bit_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.hash_count as u64).to_le_bytes());
        for &word in &self.bits {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// Deserialize a `BloomFilter` from bytes produced by [`BloomFilter::to_bytes`] using `seed`.
    pub fn from_bytes(bytes: &[u8], seed: u64) -> Result<Self> {
        if bytes.len() < BLOOM_HEADER_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "bloom filter payload too short: expected at least {BLOOM_HEADER_BYTES} bytes, got {}",
                bytes.len()
            )));
        }

        let bit_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let hash_count_u64 = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);

        let bit_len = usize::try_from(bit_len_u64).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "bloom filter bit length exceeds platform usize",
            ))
        })?;
        let hash_count = usize::try_from(hash_count_u64).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "bloom filter hash count exceeds platform usize",
            ))
        })?;

        if bit_len == 0 || hash_count == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "bloom filter bit length and hash count must be greater than zero",
            )));
        }

        let expected_words = bit_len.div_ceil(BITS_PER_WORD);
        let expected_payload = expected_words
            .checked_mul(BYTES_PER_WORD)
            .and_then(|n| n.checked_add(BLOOM_HEADER_BYTES))
            .ok_or_else(|| {
                SpacyError::InvalidInput(String::from("bloom filter byte size overflow"))
            })?;

        if bytes.len() != expected_payload {
            return Err(SpacyError::InvalidInput(format!(
                "bloom filter payload size mismatch: expected {expected_payload} bytes, got {}",
                bytes.len()
            )));
        }

        let mut bits = Vec::with_capacity(expected_words);
        for chunk in bytes[BLOOM_HEADER_BYTES..].chunks_exact(BYTES_PER_WORD) {
            bits.push(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }

        Ok(Self {
            bits,
            bit_len,
            hash_count,
            seed,
        })
    }

    #[inline]
    fn double_hash(&self, key: u64) -> (u64, u64) {
        let key_bytes = key.to_le_bytes();
        let h1 = hash64(&key_bytes, self.seed);
        let h2 = hash64(&key_bytes, self.seed.wrapping_add(BLOOM_SECONDARY_SEED_MIX)) | 1;
        (h1, h2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::hash_string;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn collections_satisfy_send_and_sync() {
        // DD:DQ-14 — Compile-time verification that all preshed replacements are Send + Sync.
        assert_send_sync::<PreshMap<String>>();
        assert_send_sync::<PreshCounter>();
        assert_send_sync::<BloomFilter>();
    }

    #[test]
    fn presh_map_crud_operations() {
        let mut map = PreshMap::with_capacity(4);
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);

        let k1 = hash_string("apple");
        let k2 = hash_string("banana");
        assert_eq!(map.insert(k1, String::from("red")), None);
        assert_eq!(map.insert(k2, String::from("yellow")), None);
        assert_eq!(map.len(), 2);
        assert!(!map.is_empty());
        assert!(map.contains_key(k1));
        assert_eq!(map.get(k1).map(String::as_str), Some("red"));

        if let Some(val) = map.get_mut(k1) {
            val.push_str("_fruit");
        }
        assert_eq!(map.get(k1).map(String::as_str), Some("red_fruit"));
        assert_eq!(
            map.insert(k1, String::from("green")),
            Some(String::from("red_fruit"))
        );

        let mut keys: Vec<u64> = map.keys().copied().collect();
        keys.sort_unstable();
        let mut expected_keys = vec![k1, k2];
        expected_keys.sort_unstable();
        assert_eq!(keys, expected_keys);

        assert_eq!(map.values().count(), 2);
        assert_eq!(map.iter().count(), 2);
        for (_, v) in map.iter_mut() {
            v.make_ascii_uppercase();
        }
        assert_eq!(map.get(k2).map(String::as_str), Some("YELLOW"));

        assert_eq!(map.remove(k1), Some(String::from("GREEN")));
        assert!(!map.contains_key(k1));
        assert_eq!(map.len(), 1);

        let cloned = map.clone();
        assert_eq!(cloned.get(k2), map.get(k2));

        map.clear();
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);
    }

    #[test]
    fn presh_counter_accumulates_and_tracks_total() {
        let mut counter = PreshCounter::with_capacity(8);
        assert!(counter.is_empty());
        assert_eq!(counter.total(), 0);

        let k1 = hash_string("the");
        let k2 = hash_string("cat");
        assert_eq!(counter.get(k1), 0);
        assert_eq!(counter.inc(k1, 3), 3);
        assert_eq!(counter.inc(k1, 2), 5);
        assert_eq!(counter.inc(k2, -1), -1);

        assert_eq!(counter.len(), 2);
        assert!(!counter.is_empty());
        assert_eq!(counter.get(k1), 5);
        assert_eq!(counter.get(k2), -1);
        assert_eq!(counter.total(), 4);

        let collected: Vec<(u64, i64)> = counter.iter().collect();
        assert_eq!(collected.len(), 2);
        assert!(collected.contains(&(k1, 5)));
        assert!(collected.contains(&(k2, -1)));
    }

    #[test]
    fn bloom_filter_rejects_zero_length() {
        let err = BloomFilter::new(0, 1).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
    }

    #[test]
    fn bloom_filter_zero_false_negatives_and_roundtrip() {
        let seed = 42u64;
        let mut filter = BloomFilter::new(4096, seed).unwrap();
        assert_eq!(filter.bit_len(), 4096);

        let keys: Vec<u64> = (0..200)
            .map(|i| hash_string(&format!("token_{i}")))
            .collect();
        for &k in &keys {
            filter.add(k);
        }

        // Zero false negatives for every inserted key.
        for &k in &keys {
            assert!(filter.contains(k), "false negative for key {k}");
        }

        // Verify upper bits (>= 8) of u64 words are genuinely utilized.
        assert!(
            filter.bits.iter().any(|&w| (w >> 8) != 0),
            "expected full 64-bit word packing to populate bits above offset 7"
        );

        // Verify seed changes bit layout.
        let mut other_seed_filter = BloomFilter::new(4096, seed + 1).unwrap();
        for &k in &keys {
            other_seed_filter.add(k);
        }
        assert_ne!(filter.bits, other_seed_filter.bits);

        // Verify deterministic byte round-trip.
        let serialized = filter.to_bytes();
        let restored = BloomFilter::from_bytes(&serialized, seed).unwrap();
        assert_eq!(restored, filter);
        for &k in &keys {
            assert!(restored.contains(k));
        }
    }

    #[test]
    fn bloom_filter_from_bytes_rejects_malformed_payloads() {
        assert!(matches!(
            BloomFilter::from_bytes(&[0u8; 4], 0),
            Err(SpacyError::InvalidInput(_))
        ));

        let mut zero_len = Vec::new();
        zero_len.extend_from_slice(&0u64.to_le_bytes());
        zero_len.extend_from_slice(&7u64.to_le_bytes());
        assert!(matches!(
            BloomFilter::from_bytes(&zero_len, 0),
            Err(SpacyError::InvalidInput(_))
        ));

        let filter = BloomFilter::new(128, 7).unwrap();
        let mut truncated = filter.to_bytes();
        truncated.pop();
        assert!(matches!(
            BloomFilter::from_bytes(&truncated, 7),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
