//! Word vector table (`Vectors`) supporting `Default` and `Floret` modes (`DQ-119`, `O-4`).
//!
//! Implements dense `Floats2d` vector storage, deterministic `key2row` mapping, floret
//! subword hashing via `spacy_infra::hash::hash128`, batched cosine `most_similar` over
//! explicit `&dyn Ops`, 4-key `msgpack_numpy` byte serialization, and `.npy` disk layouts
//! matching Python spaCy's `Vectors`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash128;
use spacy_infra::map::PreshMap;
use spacy_infra::serde::{
    json_dumps, json_loads, msgpack_dumps, msgpack_loads, read_json, write_json,
};
use spacy_tensor::array::Floats2d;
use spacy_tensor::msgpack_numpy::{dumps_floats2d, loads_floats2d};
use spacy_tensor::npy::{read_floats2d_npy_file, write_floats2d_npy_file};
use spacy_tensor::ops::{CpuOps, Ops};

use crate::attrs::AttrId;
use crate::diag::emit_warning;
use crate::strings::StringStore;
use crate::typedefs::HashId;
use crate::util::{BytesGetter, BytesSetter, ensure_path, from_bytes_map, to_bytes_map};

// DD:DQ-119 — Implement dense Vectors (Default/Floret) with msgpack_numpy and .npy serialization and Ops-injected most_similar.
// DD:DQ-14 — Preserve external mutability (&mut self) and Send + Sync bounds on Vectors.
// DD:O-4 — Release O-4 placeholder boundaries in spacy_core::vectors.
// DD:F-1 — Preserve Python spaCy Vectors error codes, floret hashing, and wire/disk formats.

/// Default metadata filename written by [`Vectors::to_disk`] and read by [`Vectors::from_disk`].
pub const VECTORS_CFG_FILENAME: &str = "vectors.cfg";
/// Binary `.npy` vector matrix filename written by [`Vectors::to_disk`].
pub const VECTORS_DATA_FILENAME: &str = "vectors";
/// MessagePack key-to-row mapping filename written by [`Vectors::to_disk`].
pub const VECTORS_KEY2ROW_FILENAME: &str = "key2row";

/// Storage mode of a [`Vectors`] table, matching Python spaCy's `spacy.vectors.Mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VectorsMode {
    /// Explicit key-to-row hash lookup table (`"default"`).
    #[default]
    Default,
    /// Subword n-gram hash table (`"floret"`).
    Floret,
}

impl VectorsMode {
    /// Return the canonical spaCy mode string (`"default"` or `"floret"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Floret => "floret",
        }
    }

    /// Parse a spaCy vectors mode string, rejecting unknown modes with `E202`.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "default" => Ok(Self::Default),
            "floret" => Ok(Self::Floret),
            other => Err(SpacyError::domain(
                "E202",
                format!(
                    "Unsupported vectors mode '{other}'. Supported modes: ['default', 'floret']."
                ),
            )),
        }
    }
}

/// Return type of [`Vectors::most_similar`] and [`Vectors::most_similar_with_ops`]:
/// `(keys_per_query, best_rows_per_query, rounded_cosine_scores)`.
pub type MostSimilarResult = (Vec<Vec<HashId>>, Vec<Vec<usize>>, Floats2d);

/// Configuration parameters for [`VectorsMode::Floret`] subword hashing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloretConfig {
    /// Minimum character n-gram length (default `0`).
    pub minn: u32,
    /// Maximum character n-gram length (default `0`).
    pub maxn: u32,
    /// Number of 32-bit hashes extracted from `MurmurHash3_x64_128` (`1..=4`, default `1`).
    pub hash_count: u32,
    /// MurmurHash3 seed (default `0`).
    pub hash_seed: u32,
    /// Beginning-of-word marker (default `"<"`).
    pub bow: String,
    /// End-of-word marker (default `">"`).
    pub eow: String,
}

impl Default for FloretConfig {
    fn default() -> Self {
        Self {
            minn: 0,
            maxn: 0,
            hash_count: 1,
            hash_seed: 0,
            bow: String::from("<"),
            eow: String::from(">"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct VectorsCfgWire {
    #[serde(default = "default_mode_str")]
    mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    minn: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    maxn: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hash_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hash_seed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bow: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    eow: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    attr: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

fn default_mode_str() -> String {
    String::from("default")
}

/// Result of a [`Vectors::find`] lookup matching spaCy's mutually-exclusive query arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorsFindResult {
    /// Row index for a single key (`-1` if missing).
    Row(isize),
    /// Row indices for multiple keys (`-1` for missing entries).
    Rows(Vec<isize>),
    /// Key hash pointing to a single row.
    Key(HashId),
    /// Key hashes pointing to multiple rows.
    Keys(Vec<HashId>),
}

/// Dense word vector table supporting [`VectorsMode::Default`] and [`VectorsMode::Floret`] (`DQ-119`).
#[derive(Debug, Clone)]
pub struct Vectors {
    data: Floats2d,
    key2row: PreshMap<usize>,
    unset: BTreeSet<usize>,
    name: Option<String>,
    mode: VectorsMode,
    floret: FloretConfig,
    attr: AttrId,
}

impl PartialEq for Vectors {
    fn eq(&self, other: &Self) -> bool {
        if self.name != other.name
            || self.mode != other.mode
            || self.floret != other.floret
            || self.attr != other.attr
            || self.data != other.data
            || self.key2row.len() != other.key2row.len()
        {
            return false;
        }
        for (&k, &v) in self.key2row.iter() {
            if other.key2row.get(k) != Some(&v) {
                return false;
            }
        }
        true
    }
}

impl Default for Vectors {
    fn default() -> Self {
        Self::new()
    }
}

impl Vectors {
    /// Create an empty `Default`-mode `Vectors` table (`shape = (0, 0)`, `name = None`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            data: Floats2d::empty(),
            key2row: PreshMap::new(),
            unset: BTreeSet::new(),
            name: None,
            mode: VectorsMode::Default,
            floret: FloretConfig::default(),
            attr: AttrId::Orth,
        }
    }

    /// Create an empty `Default`-mode `Vectors` table with an optional name.
    #[must_use]
    pub fn with_name(name: impl Into<String>) -> Self {
        let mut v = Self::new();
        v.name = Some(name.into());
        v
    }

    /// Create a zero-initialized `Default`-mode `Vectors` table with preallocated `(rows, width)` slots.
    pub fn with_shape(rows: usize, width: usize) -> Result<Self> {
        let data = Floats2d::zeros(rows, width)?;
        let unset: BTreeSet<usize> = (0..rows).collect();
        Ok(Self {
            data,
            key2row: PreshMap::new(),
            unset,
            name: None,
            mode: VectorsMode::Default,
            floret: FloretConfig::default(),
            attr: AttrId::Orth,
        })
    }

    /// Construct a `Default`-mode `Vectors` table from an existing [`Floats2d`] matrix and optional keys.
    pub fn from_data(
        data: Floats2d,
        keys: Option<&[HashId]>,
        name: Option<String>,
    ) -> Result<Self> {
        let mut vecs = Self {
            data,
            key2row: PreshMap::new(),
            unset: BTreeSet::new(),
            name,
            mode: VectorsMode::Default,
            floret: FloretConfig::default(),
            attr: AttrId::Orth,
        };
        if let Some(key_slice) = keys {
            for (i, &key) in key_slice.iter().enumerate() {
                vecs.add_with_row(key, None, Some(i))?;
            }
        }
        vecs.sync_unset();
        Ok(vecs)
    }

    /// Construct a `Floret`-mode `Vectors` table enforcing spaCy validation rules (`E861`..`E864`).
    pub fn new_floret(
        data: Option<Floats2d>,
        keys: Option<&[HashId]>,
        floret: FloretConfig,
        name: Option<String>,
        attr: AttrId,
    ) -> Result<Self> {
        if floret.maxn < floret.minn {
            return Err(SpacyError::domain(
                "E863",
                "'maxn' must be greater than or equal to 'minn'.",
            ));
        }
        if floret.hash_count < 1 || floret.hash_count >= 5 {
            return Err(SpacyError::domain(
                "E862",
                "'hash_count' must be between 1-4 for floret vectors.",
            ));
        }
        let Some(matrix) = data else {
            return Err(SpacyError::domain(
                "E864",
                "The complete vector table 'data' is required to initialize floret vectors.",
            ));
        };
        if keys.is_some() {
            return Err(SpacyError::domain(
                "E861",
                "No 'keys' should be provided when initializing floret vectors.",
            ));
        }
        Ok(Self {
            data: matrix,
            key2row: PreshMap::new(),
            unset: BTreeSet::new(),
            name,
            mode: VectorsMode::Floret,
            floret,
            attr,
        })
    }

    /// Construct a `Floret`-mode `Vectors` table initialized with a zero `(rows, width)` matrix.
    pub fn new_floret_zeros(
        rows: usize,
        width: usize,
        floret: FloretConfig,
        name: Option<String>,
        attr: AttrId,
    ) -> Result<Self> {
        let data = Floats2d::zeros(rows, width)?;
        Self::new_floret(Some(data), None, floret, name, attr)
    }

    /// Return the configured vector table name, if any.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Update the vector table name.
    pub fn set_name(&mut self, name: Option<String>) {
        self.name = name;
    }

    /// Return the vector storage mode (`Default` or `Floret`).
    #[must_use]
    pub const fn mode(&self) -> VectorsMode {
        self.mode
    }

    /// Return the floret configuration parameters.
    #[must_use]
    pub const fn floret_config(&self) -> &FloretConfig {
        &self.floret
    }

    /// Return the token/lexeme attribute used as lookup key (defaults to [`AttrId::Orth`]).
    #[must_use]
    pub const fn attr(&self) -> AttrId {
        self.attr
    }

    /// Set the token/lexeme attribute used as lookup key.
    pub fn set_attr(&mut self, attr: AttrId) {
        self.attr = attr;
    }

    /// Borrow the underlying dense [`Floats2d`] matrix.
    #[must_use]
    pub const fn data(&self) -> &Floats2d {
        &self.data
    }

    /// Return `(rows, width)` shape of the underlying vector table.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.data.nrows(), self.data.ncols())
    }

    /// Return the number of rows in the vector table (`shape().0`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.nrows()
    }

    /// Return the vector dimensionality (`shape().1`, `0` when empty).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.data.ncols()
    }

    /// Return total scalar element count (`rows * width`).
    #[must_use]
    pub fn size(&self) -> usize {
        self.data.size()
    }

    /// Return `true` when no vector elements or keys are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty() && self.key2row.is_empty()
    }

    /// Return `true` if no unassigned row slots remain (always `true` in `Floret` mode).
    #[must_use]
    pub fn is_full(&self) -> bool {
        match self.mode {
            VectorsMode::Floret => true,
            VectorsMode::Default => self.unset.is_empty(),
        }
    }

    /// Return the number of mapped keys (`0` in `Floret` mode to preserve `usize` compatibility).
    #[must_use]
    pub fn n_keys(&self) -> usize {
        match self.mode {
            VectorsMode::Default => self.key2row.len(),
            VectorsMode::Floret => 0,
        }
    }

    /// Return the signed key count matching Python spaCy (`-1` in `Floret` mode).
    #[must_use]
    pub fn n_keys_signed(&self) -> isize {
        match self.mode {
            VectorsMode::Default => self.key2row.len() as isize,
            VectorsMode::Floret => -1,
        }
    }

    /// Return all mapped keys in deterministic ascending [`HashId`] order.
    #[must_use]
    pub fn keys(&self) -> Vec<HashId> {
        let mut keys: Vec<HashId> = self.key2row.keys().copied().collect();
        keys.sort_unstable();
        keys
    }

    /// Return `true` if `key` is mapped in this vector table (always `true` in `Floret` mode).
    #[must_use]
    pub fn contains_key(&self, key: HashId) -> bool {
        match self.mode {
            VectorsMode::Floret => true,
            VectorsMode::Default => self.key2row.contains_key(key),
        }
    }

    /// Add `key` with `vector` into an existing or available row slot, returning the assigned row index.
    ///
    /// - In `Floret` mode, emits `[W115]` and returns `Ok(0)` without mutating state.
    /// - If the table is full, returns `E060`.
    /// - If `vector.len() != self.width()`, returns `E073`.
    pub fn add(&mut self, key: HashId, vector: &[f32]) -> Result<usize> {
        self.add_with_row(key, Some(vector), None)
    }

    /// Add `key` optionally supplying `vector` and/or an explicit `row` index (`E060`, `E197`, `E073`, `[W115]`).
    pub fn add_with_row(
        &mut self,
        key: HashId,
        vector: Option<&[f32]>,
        row: Option<usize>,
    ) -> Result<usize> {
        if self.mode == VectorsMode::Floret {
            emit_warning(
                "W115",
                "Skipping Vectors.add: the floret vector table cannot be modified.",
            );
            return Ok(0);
        }

        let target_row = if let Some(r) = row {
            r
        } else if let Some(&existing) = self.key2row.get(key) {
            existing
        } else {
            let Some(&next_free) = self.unset.iter().next() else {
                let (rows, cols) = self.shape();
                return Err(SpacyError::domain(
                    "E060",
                    format!(
                        "Cannot add new key to vectors: the table is full. Current shape: ({rows}, {cols})."
                    ),
                ));
            };
            next_free
        };

        if target_row >= self.data.nrows() {
            return Err(SpacyError::domain(
                "E197",
                format!("Row out of bounds, unable to add row {target_row} for key {key}."),
            ));
        }

        if let Some(vec_slice) = vector {
            if vec_slice.len() != self.data.ncols() {
                return Err(SpacyError::domain(
                    "E073",
                    format!(
                        "Cannot assign vector of length {}. Existing vectors have length {}.",
                        vec_slice.len(),
                        self.data.ncols()
                    ),
                ));
            }
            let dst = self
                .data
                .row_mut(target_row)
                .ok_or_else(|| SpacyError::Internal(String::from("vector row out of bounds")))?;
            dst.copy_from_slice(vec_slice);
        }

        self.key2row.insert(key, target_row);
        self.unset.remove(&target_row);
        Ok(target_row)
    }

    /// Retrieve a borrowed slice for `key` in `Default` mode (`E058` if missing, `E858` in `Floret` mode).
    pub fn get(&self, key: HashId) -> Result<&[f32]> {
        if self.mode == VectorsMode::Floret {
            return Err(SpacyError::domain(
                "E858",
                "The floret vector table does not support borrowed row lookup. Use get_floret_str or get_vec instead.",
            ));
        }
        let Some(&row) = self.key2row.get(key) else {
            return Err(SpacyError::domain(
                "E058",
                format!("Could not retrieve vector for key {key}."),
            ));
        };
        self.data.row(row).ok_or_else(|| {
            SpacyError::domain("E058", format!("Could not retrieve vector for key {key}."))
        })
    }

    /// Compute the floret subword vector for UTF-8 string `key` using `MurmurHash3_x64_128` 32-bit 4-split hashing.
    pub fn get_floret_str(&self, key: &str) -> Result<Vec<f32>> {
        if self.mode != VectorsMode::Floret {
            return Err(SpacyError::domain(
                "E858",
                "The default vector table does not support floret subword lookup.",
            ));
        }
        let width = self.data.ncols();
        let nrows = self.data.nrows();
        if key.is_empty() || nrows == 0 || width == 0 {
            return Ok(vec![0.0_f32; width]);
        }

        let ngrams = self.extract_floret_ngrams(key);
        let mut accum = vec![0.0_f64; width];
        let mut count = 0usize;
        let max_hashes = (self.floret.hash_count as usize).min(4);

        for ng in &ngrams {
            let (h0, h1) = hash128(ng.as_bytes(), self.floret.hash_seed);
            let hashes = [h0 & 0xffff_ffff, h0 >> 32, h1 & 0xffff_ffff, h1 >> 32];
            for &h in hashes.iter().take(max_hashes) {
                let row_idx = (h as usize) % nrows;
                let row = self.data.row(row_idx).ok_or_else(|| {
                    SpacyError::Internal(String::from("floret bucket index out of bounds"))
                })?;
                for (dst, &src) in accum.iter_mut().zip(row.iter()) {
                    *dst += f64::from(src);
                }
                count += 1;
            }
        }

        if count == 0 {
            return Ok(vec![0.0_f32; width]);
        }
        let denom = count as f64;
        Ok(accum.into_iter().map(|v| (v / denom) as f32).collect())
    }

    /// Retrieve an owned vector for `key` across both `Default` and `Floret` modes.
    pub fn get_vec(&self, key: HashId, strings: Option<&StringStore>) -> Result<Vec<f32>> {
        match self.mode {
            VectorsMode::Default => Ok(self.get(key)?.to_vec()),
            VectorsMode::Floret => {
                let Some(store) = strings else {
                    return Err(SpacyError::InvalidInput(String::from(
                        "StringStore is required to resolve HashId keys in floret mode",
                    )));
                };
                if key == 0 {
                    return Ok(vec![0.0_f32; self.data.ncols()]);
                }
                let text = store.get(key)?;
                self.get_floret_str(&text)
            }
        }
    }

    /// Retrieve vectors for a batch of keys as a `(keys.len(), width)` [`Floats2d`] matrix.
    pub fn get_batch(&self, keys: &[HashId], strings: Option<&StringStore>) -> Result<Floats2d> {
        let width = self.data.ncols();
        let mut flat = Vec::with_capacity(keys.len().saturating_mul(width));
        match self.mode {
            VectorsMode::Default => {
                for &k in keys {
                    if let Some(&row) = self.key2row.get(k) {
                        let slice = self.data.row(row).ok_or_else(|| {
                            SpacyError::Internal(String::from("vector row out of bounds"))
                        })?;
                        flat.extend_from_slice(slice);
                    } else {
                        flat.extend(std::iter::repeat_n(0.0_f32, width));
                    }
                }
            }
            VectorsMode::Floret => {
                for &k in keys {
                    let v = self.get_vec(k, strings)?;
                    flat.extend_from_slice(&v);
                }
            }
        }
        Floats2d::from_vec(keys.len(), width, flat)
    }

    /// Look up row(s) by key(s) or key(s) by row(s) (`E059` if not exactly one query set, `E858` in `Floret`).
    pub fn find(
        &self,
        key: Option<HashId>,
        keys: Option<&[HashId]>,
        row: Option<usize>,
        rows: Option<&[usize]>,
    ) -> Result<VectorsFindResult> {
        if self.mode == VectorsMode::Floret {
            return Err(SpacyError::domain(
                "E858",
                "The floret vector table does not support this operation. Use Vectors[key] instead.",
            ));
        }
        let provided = usize::from(key.is_some())
            + usize::from(keys.is_some())
            + usize::from(row.is_some())
            + usize::from(rows.is_some());
        if provided != 1 {
            return Err(SpacyError::domain(
                "E059",
                "One (and only one) keyword arg must be set for Vectors::find.",
            ));
        }

        if let Some(k) = key {
            return Ok(VectorsFindResult::Row(
                self.key2row.get(k).map_or(-1, |&r| r as isize),
            ));
        }
        if let Some(ks) = keys {
            let out: Vec<isize> = ks
                .iter()
                .map(|&k| self.key2row.get(k).map_or(-1, |&r| r as isize))
                .collect();
            return Ok(VectorsFindResult::Rows(out));
        }

        // Build deterministic row -> key mapping (lowest key wins on shared rows for determinism).
        let mut row2key: BTreeMap<usize, HashId> = BTreeMap::new();
        for k in self.keys() {
            if let Some(&r) = self.key2row.get(k) {
                row2key.entry(r).or_insert(k);
            }
        }

        if let Some(r) = row {
            let k = row2key.get(&r).copied().ok_or_else(|| {
                SpacyError::domain(
                    "E058",
                    format!("Could not retrieve key for vector row {r}."),
                )
            })?;
            return Ok(VectorsFindResult::Key(k));
        }
        if let Some(rs) = rows {
            let mut out = Vec::with_capacity(rs.len());
            for &r in rs {
                let k = row2key.get(&r).copied().ok_or_else(|| {
                    SpacyError::domain(
                        "E058",
                        format!("Could not retrieve key for vector row {r}."),
                    )
                })?;
                out.push(k);
            }
            return Ok(VectorsFindResult::Keys(out));
        }

        Err(SpacyError::domain(
            "E059",
            "One (and only one) keyword arg must be set for Vectors::find.",
        ))
    }

    /// Resize the vector matrix to `(rows, width)` (preserving existing overlapping entries).
    pub fn resize(&mut self, rows: usize, width: usize) -> Result<()> {
        let _removed = self.resize_with_options(rows, width, false)?;
        Ok(())
    }

    /// Resize the vector matrix to `(rows, width)` returning removed `(key, row)` pairs sorted by key.
    ///
    /// - In `Floret` mode, emits `[W115]` and returns `Ok(Vec::new())`.
    /// - When `inplace == true` and `width != self.width()`, returns `E193`.
    pub fn resize_with_options(
        &mut self,
        rows: usize,
        width: usize,
        inplace: bool,
    ) -> Result<Vec<(HashId, usize)>> {
        if self.mode == VectorsMode::Floret {
            emit_warning(
                "W115",
                "Skipping Vectors.resize: the floret vector table cannot be modified.",
            );
            return Ok(Vec::new());
        }
        if inplace && width != self.data.ncols() {
            return Err(SpacyError::domain(
                "E193",
                format!(
                    "Unable to resize vectors in place if the resized vector dimension ({width}) differs from the current dimension ({}).",
                    self.data.ncols()
                ),
            ));
        }

        self.data = self.data.resized(rows, width)?;
        let mut removed = Vec::new();
        for k in self.keys() {
            if let Some(&r) = self.key2row.get(k)
                && r >= rows
            {
                self.key2row.remove(k);
                removed.push((k, r));
            }
        }
        self.sync_unset();
        Ok(removed)
    }

    /// Clear all mapped keys in `Default` mode (`E859` in `Floret` mode).
    pub fn clear(&mut self) -> Result<()> {
        if self.mode == VectorsMode::Floret {
            return Err(SpacyError::domain(
                "E859",
                "The floret vector table cannot be modified.",
            ));
        }
        self.key2row.clear();
        self.sync_unset();
        Ok(())
    }

    /// Find the `n` most similar vectors per query row using the default [`CpuOps`] backend.
    pub fn most_similar(
        &self,
        queries: &Floats2d,
        batch_size: usize,
        n: usize,
        sort: bool,
    ) -> Result<MostSimilarResult> {
        let ops = CpuOps::new();
        self.most_similar_with_ops(queries, batch_size, n, sort, &ops)
    }

    /// Find the `n` most similar vectors per query row using an explicitly injected [`Ops`] backend.
    ///
    /// Matches Python spaCy's `Vectors.most_similar`: zero-norm rows remain zero without `NaN`,
    /// scores are rounded to 4 decimal places and clipped to `[-1.0, 1.0]`, `Floret` returns `E858`,
    /// and insufficient filled rows return `E198`.
    pub fn most_similar_with_ops(
        &self,
        queries: &Floats2d,
        batch_size: usize,
        n: usize,
        sort: bool,
        ops: &dyn Ops,
    ) -> Result<MostSimilarResult> {
        if self.mode == VectorsMode::Floret {
            return Err(SpacyError::domain(
                "E858",
                "The floret vector table does not support this operation.",
            ));
        }
        if batch_size == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "most_similar batch_size must be >= 1",
            )));
        }
        if n == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "most_similar n must be >= 1",
            )));
        }
        if queries.ncols() != self.data.ncols() {
            return Err(SpacyError::Tensor(format!(
                "most_similar query width {} does not match vectors width {}",
                queries.ncols(),
                self.data.ncols()
            )));
        }

        let mut row2key: BTreeMap<usize, HashId> = BTreeMap::new();
        for k in self.keys() {
            if let Some(&r) = self.key2row.get(k) {
                row2key.entry(r).or_insert(k);
            }
        }
        let filled: Vec<usize> = row2key.keys().copied().collect();
        if filled.len() < n {
            return Err(SpacyError::domain(
                "E198",
                format!(
                    "Unable to return {n} most similar vectors for the current vectors table with {} filled rows.",
                    filled.len()
                ),
            ));
        }

        let width = self.data.ncols();
        let mut filled_flat = Vec::with_capacity(filled.len().saturating_mul(width));
        for &r in &filled {
            let row = self
                .data
                .row(r)
                .ok_or_else(|| SpacyError::Internal(String::from("filled row out of bounds")))?;
            filled_flat.extend_from_slice(row);
        }
        let filled_mat = Floats2d::from_vec(filled.len(), width, filled_flat)?;
        let vectors_norm = ops.normalize_rows_l2(&filled_mat)?;

        let num_queries = queries.nrows();
        let mut out_keys: Vec<Vec<HashId>> = Vec::with_capacity(num_queries);
        let mut out_rows: Vec<Vec<usize>> = Vec::with_capacity(num_queries);
        let mut out_scores_flat: Vec<f32> = Vec::with_capacity(num_queries.saturating_mul(n));

        let mut start = 0usize;
        while start < num_queries {
            let end = (start + batch_size).min(num_queries);
            let batch = queries.slice_rows(start, end)?;
            let batch_norm = ops.normalize_rows_l2(&batch)?;
            let sims = ops.gemm(&batch_norm, &vectors_norm, false, true)?;
            let (batch_idxs, batch_vals) = ops.topk_rows(&sims, n, sort)?;

            for (idxs, vals) in batch_idxs.into_iter().zip(batch_vals) {
                let mut row_ids = Vec::with_capacity(n);
                let mut key_ids = Vec::with_capacity(n);
                for (local_idx, raw_score) in idxs.into_iter().zip(vals) {
                    let actual_row = filled[local_idx];
                    row_ids.push(actual_row);
                    if let Some(&k) = row2key.get(&actual_row) {
                        key_ids.push(k);
                    }
                    let rounded = round_4_decimals(raw_score).clamp(-1.0_f32, 1.0_f32);
                    out_scores_flat.push(rounded);
                }
                out_rows.push(row_ids);
                out_keys.push(key_ids);
            }
            start = end;
        }

        let scores = Floats2d::from_vec(num_queries, n, out_scores_flat)?;
        Ok((out_keys, out_rows, scores))
    }

    /// Serialize this `Vectors` table to deterministic MessagePack bytes (without embedded `strings`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.to_bytes_with_strings(None, &["strings"])
    }

    /// Serialize this `Vectors` table using spaCy's 4-key MessagePack bundle (`strings`, `key2row`,
    /// `vectors` via `msgpack_numpy`, `vectors.cfg` via JSON) honoring `exclude`.
    pub fn to_bytes_with_strings(
        &self,
        strings: Option<&StringStore>,
        exclude: &[&str],
    ) -> Result<Vec<u8>> {
        let cfg = self.build_cfg_wire();
        let sorted_key2row: BTreeMap<HashId, usize> = self
            .keys()
            .into_iter()
            .filter_map(|k| self.key2row.get(k).map(|&r| (k, r)))
            .collect();

        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        if let Some(store) = strings {
            getters.insert("strings", Box::new(|| store.to_bytes()));
        }
        getters.insert("key2row", Box::new(move || msgpack_dumps(&sorted_key2row)));
        getters.insert("vectors", Box::new(|| dumps_floats2d(&self.data)));
        getters.insert(
            "vectors.cfg",
            Box::new(move || Ok(json_dumps(&cfg)?.into_bytes())),
        );
        to_bytes_map(&getters, exclude)
    }

    /// Restore this `Vectors` table from MessagePack bytes (without embedded `strings`).
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.from_bytes_with_strings(bytes, None, &["strings"])
    }

    /// Restore this `Vectors` table from spaCy's 4-key MessagePack bundle honoring `exclude`.
    pub fn from_bytes_with_strings(
        &mut self,
        bytes: &[u8],
        strings: Option<&StringStore>,
        exclude: &[&str],
    ) -> Result<()> {
        let mut loaded_cfg: Option<VectorsCfgWire> = None;
        let mut loaded_data: Option<Floats2d> = None;
        let mut loaded_key2row: Option<BTreeMap<HashId, usize>> = None;

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            if let Some(store) = strings {
                setters.insert("strings", Box::new(|b| store.from_bytes(b)));
            }
            setters.insert(
                "key2row",
                Box::new(|b| {
                    let map: BTreeMap<HashId, usize> = msgpack_loads(b)?;
                    loaded_key2row = Some(map);
                    Ok(())
                }),
            );
            setters.insert(
                "vectors",
                Box::new(|b| {
                    loaded_data = Some(loads_floats2d(b)?);
                    Ok(())
                }),
            );
            setters.insert(
                "vectors.cfg",
                Box::new(|b| {
                    let text = std::str::from_utf8(b).map_err(|err| SpacyError::Serialization {
                        format: "json",
                        message: format!("invalid UTF-8 in vectors.cfg: {err}"),
                    })?;
                    loaded_cfg = Some(json_loads(text)?);
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.apply_cfg_wire(cfg)?;
        }
        if let Some(data) = loaded_data {
            self.data = data;
        }
        if let Some(map) = loaded_key2row {
            self.key2row.clear();
            for (k, r) in map {
                if r >= self.data.nrows() {
                    return Err(SpacyError::domain(
                        "E197",
                        format!("Row out of bounds, unable to add row {r} for key {k}."),
                    ));
                }
                self.key2row.insert(k, r);
            }
        }
        self.sync_unset();
        Ok(())
    }

    /// Persist this `Vectors` table to directory `path` (`vectors` `.npy`, `key2row`, `vectors.cfg`).
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        self.to_disk_with_strings(path, None, &["strings"])
    }

    /// Persist this `Vectors` table to directory `path` matching spaCy's disk layout honoring `exclude`.
    pub fn to_disk_with_strings(
        &self,
        path: impl AsRef<Path>,
        strings: Option<&StringStore>,
        exclude: &[&str],
    ) -> Result<()> {
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }

        if let Some(store) = strings
            && !is_excluded("strings", exclude)
        {
            store.to_disk(dir.join("strings.json"))?;
        }
        if !is_excluded(VECTORS_DATA_FILENAME, exclude) {
            write_floats2d_npy_file(dir.join(VECTORS_DATA_FILENAME), &self.data)?;
        }
        if !is_excluded(VECTORS_KEY2ROW_FILENAME, exclude) {
            let sorted_key2row: BTreeMap<HashId, usize> = self
                .keys()
                .into_iter()
                .filter_map(|k| self.key2row.get(k).map(|&r| (k, r)))
                .collect();
            let raw = msgpack_dumps(&sorted_key2row)?;
            fs::write(dir.join(VECTORS_KEY2ROW_FILENAME), raw)?;
        }
        if !is_excluded(VECTORS_CFG_FILENAME, exclude) {
            write_json(dir.join(VECTORS_CFG_FILENAME), &self.build_cfg_wire())?;
        }
        Ok(())
    }

    /// Load this `Vectors` table from directory `path` (`vectors` `.npy`, `key2row`, `vectors.cfg`).
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.from_disk_with_strings(path, None, &["strings"])
    }

    /// Load this `Vectors` table from directory `path` honoring `exclude`.
    pub fn from_disk_with_strings(
        &mut self,
        path: impl AsRef<Path>,
        strings: Option<&StringStore>,
        exclude: &[&str],
    ) -> Result<()> {
        let dir = ensure_path(path);

        if let Some(store) = strings
            && !is_excluded("strings", exclude)
        {
            let strings_path = dir.join("strings.json");
            if strings_path.is_file() {
                store.from_disk(&strings_path)?;
            }
        }

        let vectors_path = dir.join(VECTORS_DATA_FILENAME);
        let key2row_path = dir.join(VECTORS_KEY2ROW_FILENAME);
        let cfg_path = dir.join(VECTORS_CFG_FILENAME);

        let any_exists = vectors_path.is_file() || key2row_path.is_file() || cfg_path.is_file();
        if !any_exists {
            *self = Self::new();
            return Ok(());
        }

        let mut next = Self::new();
        if !is_excluded(VECTORS_CFG_FILENAME, exclude) {
            match read_json::<VectorsCfgWire>(&cfg_path) {
                Ok(cfg) => next.apply_cfg_wire(cfg)?,
                Err(SpacyError::Io(err)) if err.kind() == ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        if !is_excluded(VECTORS_DATA_FILENAME, exclude) && vectors_path.is_file() {
            next.data = read_floats2d_npy_file(&vectors_path)?;
        }
        if !is_excluded(VECTORS_KEY2ROW_FILENAME, exclude) && key2row_path.is_file() {
            let raw = fs::read(&key2row_path)?;
            let map: BTreeMap<HashId, usize> = msgpack_loads(&raw)?;
            for (k, r) in map {
                if r >= next.data.nrows() {
                    return Err(SpacyError::domain(
                        "E197",
                        format!("Row out of bounds, unable to add row {r} for key {k}."),
                    ));
                }
                next.key2row.insert(k, r);
            }
        }
        next.sync_unset();
        *self = next;
        Ok(())
    }

    fn build_cfg_wire(&self) -> VectorsCfgWire {
        match self.mode {
            VectorsMode::Default => VectorsCfgWire {
                mode: String::from(self.mode.as_str()),
                minn: None,
                maxn: None,
                hash_count: None,
                hash_seed: None,
                bow: None,
                eow: None,
                attr: if self.attr == AttrId::Orth {
                    None
                } else {
                    Some(self.attr.as_u64())
                },
                name: self.name.clone(),
            },
            VectorsMode::Floret => VectorsCfgWire {
                mode: String::from(self.mode.as_str()),
                minn: Some(self.floret.minn),
                maxn: Some(self.floret.maxn),
                hash_count: Some(self.floret.hash_count),
                hash_seed: Some(self.floret.hash_seed),
                bow: Some(self.floret.bow.clone()),
                eow: Some(self.floret.eow.clone()),
                attr: Some(self.attr.as_u64()),
                name: self.name.clone(),
            },
        }
    }

    fn apply_cfg_wire(&mut self, cfg: VectorsCfgWire) -> Result<()> {
        let mode = VectorsMode::parse(&cfg.mode)?;
        let attr = match cfg.attr {
            Some(raw_id) => AttrId::from_u64(raw_id).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown AttrId {raw_id} in vectors.cfg"))
            })?,
            None => AttrId::Orth,
        };
        let floret = FloretConfig {
            minn: cfg.minn.unwrap_or(0),
            maxn: cfg.maxn.unwrap_or(0),
            hash_count: cfg.hash_count.unwrap_or(1),
            hash_seed: cfg.hash_seed.unwrap_or(0),
            bow: cfg.bow.unwrap_or_else(|| String::from("<")),
            eow: cfg.eow.unwrap_or_else(|| String::from(">")),
        };
        if mode == VectorsMode::Floret {
            if floret.maxn < floret.minn {
                return Err(SpacyError::domain(
                    "E863",
                    "'maxn' must be greater than or equal to 'minn'.",
                ));
            }
            if floret.hash_count < 1 || floret.hash_count >= 5 {
                return Err(SpacyError::domain(
                    "E862",
                    "'hash_count' must be between 1-4 for floret vectors.",
                ));
            }
        }
        self.mode = mode;
        self.floret = floret;
        self.attr = attr;
        if cfg.name.is_some() {
            self.name = cfg.name;
        }
        Ok(())
    }

    fn sync_unset(&mut self) {
        self.unset.clear();
        if self.mode == VectorsMode::Floret {
            return;
        }
        let mut filled = BTreeSet::new();
        for &r in self.key2row.values() {
            filled.insert(r);
        }
        for r in 0..self.data.nrows() {
            if !filled.contains(&r) {
                self.unset.insert(r);
            }
        }
    }

    fn extract_floret_ngrams(&self, key: &str) -> Vec<String> {
        let padded = format!("{}{key}{}", self.floret.bow, self.floret.eow);
        let chars: Vec<char> = padded.chars().collect();
        let mut ngrams = vec![padded];
        let minn = self.floret.minn as usize;
        let maxn = self.floret.maxn as usize;
        for ngram_size in minn..=maxn {
            if ngram_size <= chars.len() {
                for start in 0..=(chars.len() - ngram_size) {
                    let s: String = chars[start..start + ngram_size].iter().collect();
                    ngrams.push(s);
                }
            }
        }
        ngrams
    }
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

fn round_4_decimals(val: f32) -> f32 {
    ((f64::from(val) * 10_000.0).round_ties_even() / 10_000.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strings::get_string_id;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_core_vectors_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        dir
    }

    #[test]
    fn vectors_is_send_and_sync() {
        assert_send_sync::<Vectors>();
        assert_send_sync::<VectorsMode>();
        assert_send_sync::<FloretConfig>();
    }

    #[test]
    fn default_vectors_crud_resize_find_and_error_codes() {
        let mut vecs = Vectors::with_shape(2, 3).unwrap();
        assert_eq!(vecs.shape(), (2, 3));
        assert_eq!(vecs.width(), 3);
        assert_eq!(vecs.n_keys(), 0);
        assert_eq!(vecs.n_keys_signed(), 0);
        assert!(!vecs.is_full());

        let k_cat = get_string_id("cat");
        let k_dog = get_string_id("dog");
        let k_bird = get_string_id("bird");

        assert_eq!(vecs.add(k_cat, &[1.0, 0.0, 0.0]).unwrap(), 0);
        assert_eq!(vecs.add(k_dog, &[0.0, 1.0, 0.0]).unwrap(), 1);
        assert!(vecs.is_full());
        assert_eq!(vecs.get(k_cat).unwrap(), &[1.0, 0.0, 0.0]);

        // Table full -> E060, missing key -> E058, wrong width -> E073, out-of-bounds row -> E197.
        assert_eq!(
            vecs.add(k_bird, &[0.0, 0.0, 1.0]).unwrap_err().code(),
            Some("E060")
        );
        assert_eq!(vecs.get(k_bird).unwrap_err().code(), Some("E058"));
        assert_eq!(
            vecs.add(k_cat, &[1.0, 2.0]).unwrap_err().code(),
            Some("E073")
        );
        assert_eq!(
            vecs.add_with_row(k_bird, Some(&[0.0, 0.0, 1.0]), Some(5))
                .unwrap_err()
                .code(),
            Some("E197")
        );

        // find queries and E059 validation.
        assert_eq!(
            vecs.find(Some(k_dog), None, None, None).unwrap(),
            VectorsFindResult::Row(1)
        );
        assert_eq!(
            vecs.find(Some(k_bird), None, None, None).unwrap(),
            VectorsFindResult::Row(-1)
        );
        assert_eq!(
            vecs.find(None, None, Some(0), None).unwrap(),
            VectorsFindResult::Key(k_cat)
        );
        assert_eq!(
            vecs.find(Some(k_cat), None, Some(0), None)
                .unwrap_err()
                .code(),
            Some("E059")
        );

        // resize inplace dim change -> E193; non-inplace shrink removes pruned keys.
        assert_eq!(
            vecs.resize_with_options(2, 4, true).unwrap_err().code(),
            Some("E193")
        );
        let removed = vecs.resize_with_options(1, 3, false).unwrap();
        assert_eq!(removed, vec![(k_dog, 1)]);
        assert_eq!(vecs.n_keys(), 1);
        assert!(!vecs.contains_key(k_dog));

        // Unknown mode -> E202.
        assert_eq!(
            VectorsMode::parse("invalid").unwrap_err().code(),
            Some("E202")
        );
    }

    #[test]
    fn most_similar_matches_numpy_golden_and_handles_zero_vectors_and_e198() {
        let data =
            Floats2d::from_vec(3, 3, vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, -1.0, 2.0, 2.0]).unwrap();
        let k0 = get_string_id("alpha");
        let k1 = get_string_id("zero");
        let k2 = get_string_id("beta");
        let vecs =
            Vectors::from_data(data, Some(&[k0, k1, k2]), Some(String::from("demo"))).unwrap();

        let queries = Floats2d::from_vec(2, 3, vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let (keys, rows, scores) = vecs.most_similar(&queries, 1, 3, true).unwrap();
        assert_eq!(rows[0], vec![0, 2, 1]);
        assert_eq!(keys[0], vec![k0, k2, k1]);
        // Matches offline NumPy 2.4.4 golden `sims_round4`: [1.0, 0.3333, 0.0].
        assert!((scores.row(0).unwrap()[0] - 1.0).abs() < 1e-6);
        assert!((scores.row(0).unwrap()[1] - 0.3333).abs() < 1e-6);
        assert_eq!(scores.row(0).unwrap()[2], 0.0);
        // Zero query vector produces 0.0 similarity without NaN.
        assert_eq!(scores.row(1).unwrap(), &[0.0, 0.0, 0.0]);

        // Deterministic CpuOps matches fast CpuOps.
        let det = CpuOps::deterministic();
        let (k_det, r_det, s_det) = vecs
            .most_similar_with_ops(&queries, 2, 2, true, &det)
            .unwrap();
        assert_eq!(k_det[0], vec![k0, k2]);
        assert_eq!(r_det[0], vec![0, 2]);
        assert!((s_det.row(0).unwrap()[1] - 0.3333).abs() < 1e-6);

        // Requesting more results than filled rows -> E198.
        assert_eq!(
            vecs.most_similar(&queries, 2, 4, true).unwrap_err().code(),
            Some("E198")
        );
    }

    #[test]
    fn floret_mode_validation_hashing_and_serialization_roundtrip() {
        // Validation errors E861..E864.
        let mat = Floats2d::from_vec(
            8,
            2,
            vec![
                1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 4.0,
            ],
        )
        .unwrap();
        assert_eq!(
            Vectors::new_floret(
                Some(mat.clone()),
                None,
                FloretConfig {
                    minn: 5,
                    maxn: 3,
                    ..FloretConfig::default()
                },
                None,
                AttrId::Orth,
            )
            .unwrap_err()
            .code(),
            Some("E863")
        );
        assert_eq!(
            Vectors::new_floret(
                Some(mat.clone()),
                None,
                FloretConfig {
                    hash_count: 5,
                    ..FloretConfig::default()
                },
                None,
                AttrId::Orth,
            )
            .unwrap_err()
            .code(),
            Some("E862")
        );
        assert_eq!(
            Vectors::new_floret(None, None, FloretConfig::default(), None, AttrId::Orth)
                .unwrap_err()
                .code(),
            Some("E864")
        );
        assert_eq!(
            Vectors::new_floret(
                Some(mat.clone()),
                Some(&[1]),
                FloretConfig::default(),
                None,
                AttrId::Orth,
            )
            .unwrap_err()
            .code(),
            Some("E861")
        );

        let mut fl = Vectors::new_floret(
            Some(mat),
            None,
            FloretConfig {
                minn: 3,
                maxn: 4,
                hash_count: 2,
                hash_seed: 0,
                bow: String::from("<"),
                eow: String::from(">"),
            },
            Some(String::from("floret_demo")),
            AttrId::Orth,
        )
        .unwrap();
        assert_eq!(fl.mode(), VectorsMode::Floret);
        assert_eq!(fl.n_keys(), 0);
        assert_eq!(fl.n_keys_signed(), -1);
        assert!(fl.is_full());
        assert!(fl.contains_key(get_string_id("anything")));

        // Unsupported operations in floret mode.
        assert_eq!(fl.clear().unwrap_err().code(), Some("E859"));
        assert_eq!(
            fl.find(Some(1), None, None, None).unwrap_err().code(),
            Some("E858")
        );
        let q = Floats2d::zeros(1, 2).unwrap();
        assert_eq!(
            fl.most_similar(&q, 1, 1, true).unwrap_err().code(),
            Some("E858")
        );

        // add / resize emit W115 and are no-ops.
        assert_eq!(fl.add(1, &[0.5, 0.5]).unwrap(), 0);
        assert!(fl.resize_with_options(4, 2, false).unwrap().is_empty());
        assert_eq!(fl.shape(), (8, 2));

        let v_cat = fl.get_floret_str("cat").unwrap();
        assert_eq!(v_cat.len(), 2);
        assert_eq!(fl.get_floret_str("").unwrap(), vec![0.0, 0.0]);

        // Bytes & disk roundtrip preserve floret config and exact vector output.
        let bytes = fl.to_bytes().unwrap();
        let mut from_b = Vectors::new();
        from_b.from_bytes(&bytes).unwrap();
        assert_eq!(from_b, fl);
        assert_eq!(from_b.get_floret_str("cat").unwrap(), v_cat);

        let dir = temp_dir("floret_disk");
        fl.to_disk(&dir).unwrap();
        assert!(dir.join(VECTORS_DATA_FILENAME).is_file());
        assert!(dir.join(VECTORS_KEY2ROW_FILENAME).is_file());
        assert!(dir.join(VECTORS_CFG_FILENAME).is_file());
        let mut from_d = Vectors::new();
        from_d.from_disk(&dir).unwrap();
        assert_eq!(from_d, fl);
        assert_eq!(from_d.get_floret_str("cat").unwrap(), v_cat);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn default_vectors_bytes_and_npy_disk_roundtrip_are_deterministic() {
        let mut vecs = Vectors::with_shape(3, 2).unwrap();
        vecs.set_name(Some(String::from("en_vectors")));
        let k1 = get_string_id("apple");
        let k2 = get_string_id("orange");
        vecs.add(k1, &[1.0, -2.5]).unwrap();
        vecs.add(k2, &[3.25, 0.0]).unwrap();

        let bytes_a = vecs.to_bytes().unwrap();
        let bytes_b = vecs.to_bytes().unwrap();
        assert_eq!(bytes_a, bytes_b);

        let mut loaded = Vectors::new();
        loaded.from_bytes(&bytes_a).unwrap();
        assert_eq!(loaded, vecs);

        let dir = temp_dir("default_disk");
        vecs.to_disk(&dir).unwrap();
        // Verify on-disk `vectors` file has genuine NumPy .npy magic header.
        let raw_npy = fs::read(dir.join(VECTORS_DATA_FILENAME)).unwrap();
        assert_eq!(&raw_npy[..6], b"\x93NUMPY");

        let mut from_disk = Vectors::new();
        from_disk.from_disk(&dir).unwrap();
        assert_eq!(from_disk, vecs);
        fs::remove_dir_all(&dir).unwrap();
    }
}
