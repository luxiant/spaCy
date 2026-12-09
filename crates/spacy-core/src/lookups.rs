//! Lookup tables and containers (`LookupValue`, `Table`, `Lookups`) backed by
//! deterministic `BTreeMap` storage and [`spacy_infra::map::BloomFilter`].

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::map::BloomFilter;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::strings::get_string_id;
use crate::typedefs::HashId;
use crate::util::ensure_path;

// DD:DQ-38 — Isolate lookup values behind LookupValue, pair BTreeMap with BloomFilter, and keep external mutability.

/// Default bit length of a [`Table`]'s internal [`BloomFilter`] (`8192` bits = `1 KiB`).
pub const DEFAULT_TABLE_BLOOM_BITS: usize = 8192;

/// Fixed seed used for [`Table`] Bloom filters to ensure deterministic serialization.
pub const DEFAULT_TABLE_BLOOM_SEED: u64 = 0;

/// Default filename used by [`Lookups::to_disk`] and [`Lookups::from_disk`].
pub const DEFAULT_LOOKUPS_FILENAME: &str = "lookups.bin";

/// Crate-owned neutral value model for lookup table entries (isolates `serde_json::Value`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LookupValue {
    /// Null / absent sentinel value.
    Null,
    /// Boolean flag.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// 64-bit IEEE-754 floating-point value.
    Float(f64),
    /// UTF-8 string value.
    String(String),
    /// Ordered list of nested lookup values.
    Array(Vec<LookupValue>),
    /// Deterministically sorted map of string keys to nested lookup values.
    Map(BTreeMap<String, LookupValue>),
}

/// Trait enabling [`Table`] methods to accept both string keys and pre-hashed [`HashId`] keys.
///
/// String keys are converted via [`get_string_id`], matching Python spaCy's `Table` semantics.
pub trait LookupKey {
    /// Convert this key into its canonical spaCy [`HashId`].
    fn into_hash_id(self) -> HashId;
}

impl LookupKey for HashId {
    #[inline]
    fn into_hash_id(self) -> HashId {
        self
    }
}

impl LookupKey for &str {
    #[inline]
    fn into_hash_id(self) -> HashId {
        get_string_id(self)
    }
}

impl LookupKey for String {
    #[inline]
    fn into_hash_id(self) -> HashId {
        get_string_id(&self)
    }
}

impl LookupKey for &String {
    #[inline]
    fn into_hash_id(self) -> HashId {
        get_string_id(self)
    }
}

#[derive(Serialize, Deserialize)]
struct TableWire {
    name: String,
    entries: BTreeMap<HashId, LookupValue>,
    bloom: Vec<u8>,
    default_value: Option<LookupValue>,
}

/// A deterministic lookup table keyed by [`HashId`] with an attached [`BloomFilter`]
/// and an optional fallback `default_value`.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    name: String,
    entries: BTreeMap<HashId, LookupValue>,
    bloom: BloomFilter,
    default_value: Option<LookupValue>,
}

impl Table {
    /// Create a new empty `Table` with the default Bloom filter size ([`DEFAULT_TABLE_BLOOM_BITS`]).
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        // INVARIANT: DEFAULT_TABLE_BLOOM_BITS (8192) is a strictly positive compile-time constant.
        let bloom = BloomFilter::new(DEFAULT_TABLE_BLOOM_BITS, DEFAULT_TABLE_BLOOM_SEED)
            .expect("DEFAULT_TABLE_BLOOM_BITS is non-zero");
        Self {
            name: name.into(),
            entries: BTreeMap::new(),
            bloom,
            default_value: None,
        }
    }

    /// Create a new empty `Table` with an explicit Bloom filter size in bits.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `bit_len` is `0`.
    pub fn with_bloom_bits(name: impl Into<String>, bit_len: usize) -> Result<Self> {
        let bloom = BloomFilter::new(bit_len, DEFAULT_TABLE_BLOOM_SEED)?;
        Ok(Self {
            name: name.into(),
            entries: BTreeMap::new(),
            bloom,
            default_value: None,
        })
    }

    /// Attach a default fallback value returned by [`Self::get`] when a key is absent.
    #[must_use]
    pub fn with_default(mut self, default: LookupValue) -> Self {
        self.default_value = Some(default);
        self
    }

    /// Update or clear the default fallback value in place.
    pub fn set_default(&mut self, default: Option<LookupValue>) {
        self.default_value = default;
    }

    /// Return the configured fallback value, if any.
    #[must_use]
    pub fn default_value(&self) -> Option<&LookupValue> {
        self.default_value.as_ref()
    }

    /// Return the name of this table.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Insert or overwrite `key` with `value`, returning the previous value if present.
    pub fn set<K: LookupKey>(&mut self, key: K, value: LookupValue) -> Option<LookupValue> {
        let id = key.into_hash_id();
        self.bloom.add(id);
        self.entries.insert(id, value)
    }

    /// Look up `key`, returning the stored value or the configured `default_value` when absent.
    #[must_use]
    pub fn get<K: LookupKey>(&self, key: K) -> Option<&LookupValue> {
        let id = key.into_hash_id();
        if !self.bloom.contains(id) {
            return self.default_value.as_ref();
        }
        self.entries.get(&id).or(self.default_value.as_ref())
    }

    /// Return `true` if `key` exists in this table, short-circuiting misses via the Bloom filter.
    #[must_use]
    pub fn contains<K: LookupKey>(&self, key: K) -> bool {
        let id = key.into_hash_id();
        if !self.bloom.contains(id) {
            return false;
        }
        self.entries.contains_key(&id)
    }

    /// Remove `key` from the table and return its previous value, if present.
    pub fn remove<K: LookupKey>(&mut self, key: K) -> Option<LookupValue> {
        let id = key.into_hash_id();
        self.entries.remove(&id)
    }

    /// Return the number of entries in this table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if this table contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return a deterministic reference to the underlying sorted `BTreeMap`.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<HashId, LookupValue> {
        &self.entries
    }

    /// Return the bit length of the underlying [`BloomFilter`].
    #[must_use]
    pub fn bloom_bit_len(&self) -> usize {
        self.bloom.bit_len()
    }

    /// Serialize this table (name, entries, Bloom filter, default value) to MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let wire = TableWire {
            name: self.name.clone(),
            entries: self.entries.clone(),
            bloom: self.bloom.to_bytes(),
            default_value: self.default_value.clone(),
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize MessagePack bytes into this table, replacing its previous state atomically.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let wire: TableWire = msgpack_loads(bytes)?;
        let bloom = BloomFilter::from_bytes(&wire.bloom, DEFAULT_TABLE_BLOOM_SEED)?;
        self.name = wire.name;
        self.entries = wire.entries;
        self.bloom = bloom;
        self.default_value = wire.default_value;
        Ok(())
    }
}

/// Named container of lookup [`Table`]s (such as lemmatization or normalization tables).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Lookups {
    tables: BTreeMap<String, Table>,
}

impl Lookups {
    /// Create an empty `Lookups` container.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn duplicate_table_error(name: &str) -> SpacyError {
        SpacyError::domain(
            "E158",
            format!("Can't add table '{name}' to lookups because it already exists."),
        )
    }

    fn missing_table_error(&self, name: &str) -> SpacyError {
        let available: Vec<&str> = self.tables();
        SpacyError::domain(
            "E159",
            format!("Can't find table '{name}' in lookups. Available tables: {available:?}"),
        )
    }

    /// Create and add a new empty table named `name`.
    ///
    /// Returns [`SpacyError::Domain`] (`E158`) if a table with `name` already exists.
    pub fn add_table(&mut self, name: impl Into<String>) -> Result<&mut Table> {
        let name = name.into();
        match self.tables.entry(name.clone()) {
            Entry::Occupied(_) => Err(Self::duplicate_table_error(&name)),
            Entry::Vacant(slot) => Ok(slot.insert(Table::new(name))),
        }
    }

    /// Insert a pre-constructed [`Table`] under its own name, rejecting duplicates (`E158`).
    pub fn add_table_with(&mut self, table: Table) -> Result<&mut Table> {
        let name = table.name().to_string();
        match self.tables.entry(name.clone()) {
            Entry::Occupied(_) => Err(Self::duplicate_table_error(&name)),
            Entry::Vacant(slot) => Ok(slot.insert(table)),
        }
    }

    /// Insert or replace a table under `name`.
    pub fn set_table(&mut self, name: impl Into<String>, table: Table) {
        self.tables.insert(name.into(), table);
    }

    /// Retrieve an immutable reference to the table named `name`, or return `E159`.
    pub fn get_table(&self, name: &str) -> Result<&Table> {
        self.tables
            .get(name)
            .ok_or_else(|| self.missing_table_error(name))
    }

    /// Retrieve a mutable reference to the table named `name`, or return `E159`.
    pub fn get_table_mut(&mut self, name: &str) -> Result<&mut Table> {
        if !self.tables.contains_key(name) {
            return Err(self.missing_table_error(name));
        }
        self.tables.get_mut(name).ok_or_else(|| {
            SpacyError::Internal(format!("lookup table '{name}' disappeared after check"))
        })
    }

    /// Remove and return the table named `name`, or return `E159` if absent.
    pub fn remove_table(&mut self, name: &str) -> Result<Table> {
        match self.tables.remove(name) {
            Some(table) => Ok(table),
            None => Err(self.missing_table_error(name)),
        }
    }

    /// Return `true` if a table named `name` is present.
    #[must_use]
    pub fn has_table(&self, name: &str) -> bool {
        self.tables.contains_key(name)
    }

    /// Return all table names in deterministic ascending order.
    #[must_use]
    pub fn tables(&self) -> Vec<&str> {
        self.tables.keys().map(String::as_str).collect()
    }

    /// Return the number of tables stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tables.len()
    }

    /// Return `true` if no tables are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// Serialize all tables into deterministic MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut raw_tables: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        for (name, table) in &self.tables {
            raw_tables.insert(name.clone(), table.to_bytes()?);
        }
        msgpack_dumps(&raw_tables)
    }

    /// Deserialize MessagePack bytes into this container, replacing existing tables atomically.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let raw_tables: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
        let mut loaded = BTreeMap::new();
        for (name, payload) in raw_tables {
            let mut table = Table::new(name.clone());
            table.from_bytes(&payload)?;
            loaded.insert(name, table);
        }
        self.tables = loaded;
        Ok(())
    }

    /// Save all tables into `path / "lookups.bin"`, creating `path` if needed.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }
        let filepath = dir.join(DEFAULT_LOOKUPS_FILENAME);
        let bytes = self.to_bytes()?;
        fs::write(filepath, bytes)?;
        Ok(())
    }

    /// Load tables from `path / "lookups.bin"`.
    ///
    /// Matches Python spaCy's `Lookups.from_disk`: if `lookups.bin` does not exist,
    /// clears the container and returns `Ok(())`. Any other I/O or deserialization
    /// error is propagated.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let dir = ensure_path(path);
        let filepath = dir.join(DEFAULT_LOOKUPS_FILENAME);
        match fs::read(&filepath) {
            Ok(bytes) => self.from_bytes(&bytes),
            Err(err) if err.kind() == ErrorKind::NotFound => {
                self.tables.clear();
                Ok(())
            }
            Err(err) => Err(SpacyError::Io(err)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_core_lookups_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        dir
    }

    #[test]
    fn lookups_and_table_are_send_and_sync() {
        assert_send_sync::<LookupValue>();
        assert_send_sync::<Table>();
        assert_send_sync::<Lookups>();
    }

    #[test]
    fn table_interoperable_string_and_hash_keys_bloom_default_and_bytes_roundtrip() {
        let mut table = Table::with_bloom_bits("lemma_lookup", 16384)
            .unwrap()
            .with_default(LookupValue::String(String::from("<UNK>")));
        assert_eq!(table.name(), "lemma_lookup");
        assert_eq!(table.bloom_bit_len(), 16384);
        assert!(table.is_empty());

        let dogs_id = get_string_id("dogs");
        table.set("dogs", LookupValue::String(String::from("dog")));
        table.set(
            get_string_id("ran"),
            LookupValue::String(String::from("run")),
        );
        table.set("count", LookupValue::Int(42));
        table.set("score", LookupValue::Float(1.5));
        table.set("flag", LookupValue::Bool(true));

        assert_eq!(table.len(), 5);
        assert!(table.contains("dogs"));
        assert!(table.contains(dogs_id));
        assert!(!table.contains("unseen"));
        assert_eq!(
            table.get(dogs_id),
            Some(&LookupValue::String(String::from("dog")))
        );
        assert_eq!(
            table.get("ran"),
            Some(&LookupValue::String(String::from("run")))
        );
        assert_eq!(
            table.get("missing"),
            Some(&LookupValue::String(String::from("<UNK>")))
        );

        let bytes = table.to_bytes().unwrap();
        let mut restored = Table::new("placeholder");
        restored.from_bytes(&bytes).unwrap();
        assert_eq!(restored, table);
        assert_eq!(restored.get("count"), Some(&LookupValue::Int(42)));
        assert_eq!(restored.get("score"), Some(&LookupValue::Float(1.5)));
        assert_eq!(restored.get("flag"), Some(&LookupValue::Bool(true)));

        assert_eq!(
            restored.remove("dogs"),
            Some(LookupValue::String(String::from("dog")))
        );
        assert!(!restored.contains("dogs"));
    }

    #[test]
    fn lookups_crud_domain_errors_and_disk_roundtrip() {
        let mut lookups = Lookups::new();
        assert!(lookups.is_empty());

        {
            let tbl = lookups.add_table("lexeme_norm").unwrap();
            tbl.set("colour", LookupValue::String(String::from("color")));
        }

        let dup_err = lookups.add_table("lexeme_norm").unwrap_err();
        assert_eq!(dup_err.code(), Some("E158"));

        let missing_err = lookups.get_table("nope").unwrap_err();
        assert_eq!(missing_err.code(), Some("E159"));

        let missing_rm = lookups.remove_table("nope").unwrap_err();
        assert_eq!(missing_rm.code(), Some("E159"));

        let dir = temp_dir("rt");
        lookups.to_disk(&dir).unwrap();
        assert!(dir.join("lookups.bin").is_file());

        let mut loaded = Lookups::new();
        loaded.from_disk(&dir).unwrap();
        assert_eq!(loaded, lookups);

        // Missing lookups.bin succeeds with an empty container.
        let empty_dir = temp_dir("missing");
        fs::create_dir_all(&empty_dir).unwrap();
        loaded.from_disk(&empty_dir).unwrap();
        assert!(loaded.is_empty());

        fs::remove_dir_all(&dir).unwrap();
        fs::remove_dir_all(&empty_dir).unwrap();
    }
}
