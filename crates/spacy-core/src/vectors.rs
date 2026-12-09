//! Placeholder empty-state word vector container (`Vectors`) until the ML/tensor arc (`O-4`).

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads, read_json, write_json};

use crate::typedefs::HashId;
use crate::util::ensure_path;

// DD:DQ-40 — Provide empty-state metadata queries and return Unimplemented(O-4) for vector data ops.
// DD:O-4 — Defer dense vector storage and msgpack_numpy deserialization to the ML/tensor arc.

/// Default metadata filename written by [`Vectors::to_disk`] and read by [`Vectors::from_disk`].
pub const VECTORS_CFG_FILENAME: &str = "vectors.cfg";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct VectorsMeta {
    name: Option<String>,
    width: usize,
    n_keys: usize,
}

/// Placeholder word vector table exposing empty-state metadata queries.
///
/// Actual vector insertion, lookup, resizing, and non-empty vector serialization
/// return [`SpacyError::Unimplemented`] referencing deferred item `"O-4"`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Vectors {
    name: Option<String>,
    width: usize,
    n_keys: usize,
}

impl Vectors {
    /// Create an empty `Vectors` container (`name = None`, `width = 0`, `n_keys = 0`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty `Vectors` container with an optional table name.
    #[must_use]
    pub fn with_name(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            width: 0,
            n_keys: 0,
        }
    }

    /// Return the configured vector table name, if any.
    #[must_use]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Return the vector dimensionality (`0` when empty).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Return the number of keys mapped in the vector table (`0` when empty).
    #[must_use]
    pub const fn n_keys(&self) -> usize {
        self.n_keys
    }

    /// Return `(rows, width)` shape of the vector table (`(0, 0)` when empty).
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.n_keys, self.width)
    }

    /// Return `true` when no vector rows or dimensions are allocated.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 && self.n_keys == 0
    }

    /// Unimplemented in `core-1`: returns `SpacyError::Unimplemented { deferred_id: "O-4" }`.
    pub fn add(&mut self, _key: HashId, _vector: &[f32]) -> Result<usize> {
        Err(SpacyError::Unimplemented { deferred_id: "O-4" })
    }

    /// Unimplemented in `core-1`: returns `SpacyError::Unimplemented { deferred_id: "O-4" }`.
    pub fn get(&self, _key: HashId) -> Result<&[f32]> {
        Err(SpacyError::Unimplemented { deferred_id: "O-4" })
    }

    /// Unimplemented in `core-1`: returns `SpacyError::Unimplemented { deferred_id: "O-4" }`.
    pub fn resize(&mut self, _rows: usize, _width: usize) -> Result<()> {
        Err(SpacyError::Unimplemented { deferred_id: "O-4" })
    }

    /// Serialize empty-state metadata to MessagePack bytes.
    ///
    /// Returns `SpacyError::Unimplemented { deferred_id: "O-4" }` if non-empty.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.is_empty() {
            return Err(SpacyError::Unimplemented { deferred_id: "O-4" });
        }
        let meta = VectorsMeta {
            name: self.name.clone(),
            width: 0,
            n_keys: 0,
        };
        msgpack_dumps(&meta)
    }

    /// Restore empty-state metadata from MessagePack bytes.
    ///
    /// Returns `SpacyError::Unimplemented { deferred_id: "O-4" }` if the payload
    /// declares non-zero `width` or `n_keys`.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let meta: VectorsMeta = msgpack_loads(bytes)?;
        if meta.width > 0 || meta.n_keys > 0 {
            return Err(SpacyError::Unimplemented { deferred_id: "O-4" });
        }
        self.name = meta.name;
        self.width = 0;
        self.n_keys = 0;
        Ok(())
    }

    /// Persist empty-state vector metadata to `path / "vectors.cfg"`.
    ///
    /// Returns `SpacyError::Unimplemented { deferred_id: "O-4" }` if non-empty.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        if !self.is_empty() {
            return Err(SpacyError::Unimplemented { deferred_id: "O-4" });
        }
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }
        let meta = VectorsMeta {
            name: self.name.clone(),
            width: 0,
            n_keys: 0,
        };
        write_json(dir.join(VECTORS_CFG_FILENAME), &meta)
    }

    /// Load empty-state vector metadata from `path / "vectors.cfg"`.
    ///
    /// Succeeds with an empty default if `vectors.cfg` does not exist; returns
    /// `SpacyError::Unimplemented { deferred_id: "O-4" }` if the file describes
    /// non-empty vectors (`width > 0 || n_keys > 0`).
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let dir = ensure_path(path);
        let cfg_path = dir.join(VECTORS_CFG_FILENAME);
        match read_json::<VectorsMeta>(&cfg_path) {
            Ok(meta) => {
                if meta.width > 0 || meta.n_keys > 0 {
                    return Err(SpacyError::Unimplemented { deferred_id: "O-4" });
                }
                self.name = meta.name;
                self.width = 0;
                self.n_keys = 0;
                Ok(())
            }
            Err(SpacyError::Io(err)) if err.kind() == ErrorKind::NotFound => {
                *self = Self::new();
                Ok(())
            }
            Err(err) => Err(err),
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
    }

    #[test]
    fn empty_state_queries_and_o4_unimplemented_errors() {
        let mut vecs = Vectors::new();
        assert_eq!(vecs.name(), None);
        assert_eq!(vecs.width(), 0);
        assert_eq!(vecs.n_keys(), 0);
        assert_eq!(vecs.shape(), (0, 0));
        assert!(vecs.is_empty());

        assert!(matches!(
            vecs.add(1, &[0.1, 0.2]),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));
        assert!(matches!(
            vecs.get(1),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));
        assert!(matches!(
            vecs.resize(10, 300),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));
    }

    #[test]
    fn empty_metadata_roundtrip_and_non_empty_payload_rejection() {
        let vecs = Vectors::with_name("en_vectors");
        let bytes = vecs.to_bytes().unwrap();
        let mut loaded = Vectors::new();
        loaded.from_bytes(&bytes).unwrap();
        assert_eq!(loaded, vecs);

        let non_empty_bytes = msgpack_dumps(&VectorsMeta {
            name: Some(String::from("dense")),
            width: 300,
            n_keys: 1000,
        })
        .unwrap();
        assert!(matches!(
            loaded.from_bytes(&non_empty_bytes),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));

        let dir = temp_dir("rt");
        vecs.to_disk(&dir).unwrap();
        let mut from_disk = Vectors::new();
        from_disk.from_disk(&dir).unwrap();
        assert_eq!(from_disk, vecs);

        // Non-empty vectors.cfg on disk triggers O-4 error.
        write_json(
            dir.join(VECTORS_CFG_FILENAME),
            &VectorsMeta {
                name: None,
                width: 64,
                n_keys: 0,
            },
        )
        .unwrap();
        assert!(matches!(
            from_disk.from_disk(&dir),
            Err(SpacyError::Unimplemented { deferred_id: "O-4" })
        ));

        fs::remove_dir_all(&dir).unwrap();
    }
}
