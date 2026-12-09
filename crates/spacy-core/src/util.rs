//! Low-level path and `exclude`-filtered serialization helpers for `spacy-core`.
//!
//! Higher-level loaders that depend on `Language` are intentionally excluded
//! from this module to avoid cyclic dependencies.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spacy_infra::error::Result;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

// DD:DQ-41 — Isolate low-level path and exclude-filtered serialization helpers from Language.

/// Normalize a path-like reference into an owned [`PathBuf`].
#[must_use]
pub fn ensure_path(path: impl AsRef<Path>) -> PathBuf {
    path.as_ref().to_path_buf()
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

/// Type alias for a field byte-serializer callback used by [`to_bytes_map`].
pub type BytesGetter<'a> = Box<dyn Fn() -> Result<Vec<u8>> + 'a>;

/// Type alias for a field byte-deserializer callback used by [`from_bytes_map`].
pub type BytesSetter<'a> = Box<dyn FnMut(&[u8]) -> Result<()> + 'a>;

/// Type alias for a field disk-writer callback used by [`to_disk_dir`].
pub type DiskWriter<'a> = Box<dyn Fn(&Path) -> Result<()> + 'a>;

/// Type alias for a field disk-reader callback used by [`from_disk_dir`].
pub type DiskReader<'a> = Box<dyn FnMut(&Path) -> Result<()> + 'a>;

/// Serialize a deterministic map of named byte payloads into a single MessagePack bundle,
/// skipping any key listed in `exclude`.
pub fn to_bytes_map(
    getters: &BTreeMap<&str, BytesGetter<'_>>,
    exclude: &[&str],
) -> Result<Vec<u8>> {
    let mut bundle: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (&key, getter) in getters {
        if !is_excluded(key, exclude) {
            bundle.insert(key.to_string(), getter()?);
        }
    }
    msgpack_dumps(&bundle)
}

/// Deserialize a MessagePack bundle created by [`to_bytes_map`] and invoke each matching setter
/// whose key is not listed in `exclude`.
pub fn from_bytes_map(
    bytes: &[u8],
    setters: &mut BTreeMap<&str, BytesSetter<'_>>,
    exclude: &[&str],
) -> Result<()> {
    let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
    for (&key, setter) in setters.iter_mut() {
        if !is_excluded(key, exclude)
            && let Some(payload) = bundle.get(key)
        {
            setter(payload)?;
        }
    }
    Ok(())
}

/// Persist named subcomponents into `dir`, creating the directory if needed and skipping
/// entries listed in `exclude`.
pub fn to_disk_dir(
    dir: impl AsRef<Path>,
    writers: &BTreeMap<&str, DiskWriter<'_>>,
    exclude: &[&str],
) -> Result<()> {
    let root = ensure_path(dir);
    if !root.exists() {
        fs::create_dir_all(&root)?;
    }
    for (&key, writer) in writers {
        if !is_excluded(key, exclude) {
            writer(&root.join(key))?;
        }
    }
    Ok(())
}

/// Load named subcomponents from `dir`, skipping entries listed in `exclude`.
pub fn from_disk_dir(
    dir: impl AsRef<Path>,
    readers: &mut BTreeMap<&str, DiskReader<'_>>,
    exclude: &[&str],
) -> Result<()> {
    let root = ensure_path(dir);
    for (&key, reader) in readers.iter_mut() {
        if !is_excluded(key, exclude) {
            reader(&root.join(key))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_core_util_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        dir
    }

    #[test]
    fn bytes_map_roundtrip_and_exclude_filtering() {
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("strings", Box::new(|| Ok(b"hello".to_vec())));
        getters.insert("meta.json", Box::new(|| Ok(b"{}".to_vec())));
        getters.insert("lookups", Box::new(|| Ok(b"tbl".to_vec())));

        let payload = to_bytes_map(&getters, &["meta"]).unwrap();

        let mut loaded_strings = Vec::new();
        let mut loaded_meta = Vec::new();
        let mut loaded_lookups = Vec::new();

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            setters.insert(
                "strings",
                Box::new(|b| {
                    loaded_strings = b.to_vec();
                    Ok(())
                }),
            );
            setters.insert(
                "meta.json",
                Box::new(|b| {
                    loaded_meta = b.to_vec();
                    Ok(())
                }),
            );
            setters.insert(
                "lookups",
                Box::new(|b| {
                    loaded_lookups = b.to_vec();
                    Ok(())
                }),
            );
            from_bytes_map(&payload, &mut setters, &["lookups"]).unwrap();
        }

        assert_eq!(loaded_strings, b"hello");
        assert!(loaded_meta.is_empty());
        assert!(loaded_lookups.is_empty());
    }

    #[test]
    fn disk_dir_roundtrip_and_exclude_filtering() {
        let dir = temp_dir("disk_rt");
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "strings.json",
            Box::new(|p| {
                fs::write(p, b"[\"a\",\"b\"]")?;
                Ok(())
            }),
        );
        writers.insert(
            "vectors.cfg",
            Box::new(|p| {
                fs::write(p, b"{}")?;
                Ok(())
            }),
        );

        to_disk_dir(&dir, &writers, &["vectors"]).unwrap();
        assert!(dir.join("strings.json").is_file());
        assert!(!dir.join("vectors.cfg").exists());

        let mut read_strings = String::new();
        let mut read_vectors = false;
        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            readers.insert(
                "strings.json",
                Box::new(|p| {
                    read_strings = fs::read_to_string(p)?;
                    Ok(())
                }),
            );
            readers.insert(
                "vectors.cfg",
                Box::new(|_p| {
                    read_vectors = true;
                    Ok(())
                }),
            );
            from_disk_dir(&dir, &mut readers, &["vectors"]).unwrap();
        }

        assert_eq!(read_strings, "[\"a\",\"b\"]");
        assert!(!read_vectors);
        fs::remove_dir_all(&dir).unwrap();
    }
}
