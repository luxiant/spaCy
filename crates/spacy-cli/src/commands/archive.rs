//! Deterministic `.tar.gz` creation and Zip Slip-hardened `.tar.gz`/`.whl` extraction.

use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, Write};
use std::path::{Component, Path, PathBuf};

use flate2::read::GzDecoder;
use flate2::{Compression, GzBuilder};
use spacy::error::{Result, SpacyError};

// DD:DQ-224 — Isolate tar and minimal deflate-flate2 zip archive codecs inside spacy-cli.
// DD:DQ-225 — Build deterministic .tar.gz sdists with lexicographical ordering and normalized header metadata.
// DD:DQ-226 — Strictly block path traversal (..), absolute paths, and symlink/hardlink Zip Slip attacks.
// DD:DQ-349 — Enforce 10,000-entry, 1 GiB single-file, and 4 GiB total decompression limits via Read::take streaming.

/// Maximum number of archive entries permitted during `.tar.gz` or `.whl` extraction.
pub(crate) const MAX_ARCHIVE_ENTRIES: usize = 10_000;
/// Maximum uncompressed size of any single extracted file (1 GiB).
pub(crate) const MAX_ARCHIVE_SINGLE_FILE_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum cumulative uncompressed bytes extracted from a single archive (4 GiB).
pub(crate) const MAX_ARCHIVE_TOTAL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Streaming buffer chunk size for bounded archive extraction (64 KiB).
const EXTRACT_CHUNK_BYTES: usize = 64 * 1024;

/// Configurable decompression limits for `.tar.gz` and `.whl` archive extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArchiveExtractLimits {
    pub(crate) max_entries: usize,
    pub(crate) max_single_file_bytes: u64,
    pub(crate) max_total_bytes: u64,
}

impl ArchiveExtractLimits {
    /// Production safety limits (`10,000` entries, `1 GiB` per file, `4 GiB` total).
    pub(crate) const DEFAULT: Self = Self {
        max_entries: MAX_ARCHIVE_ENTRIES,
        max_single_file_bytes: MAX_ARCHIVE_SINGLE_FILE_BYTES,
        max_total_bytes: MAX_ARCHIVE_TOTAL_BYTES,
    };
}

/// Validate an archive entry path and compute its safe relative [`PathBuf`] inside `dest_dir`.
///
/// Strictly rejects absolute paths, Windows prefixes, `..` parent traversal, null bytes,
/// and empty paths.
pub(crate) fn validate_archive_entry_path(raw_path: &Path) -> Result<PathBuf> {
    let raw_str = raw_path.to_str().ok_or_else(|| {
        SpacyError::InvalidInput(String::from(
            "Archive entry path contains invalid non-UTF-8 characters.",
        ))
    })?;
    if raw_str.contains('\0') {
        return Err(SpacyError::InvalidInput(String::from(
            "Archive entry path contains a null byte.",
        )));
    }
    // Reject Windows-style backslash traversal even on Unix hosts.
    if raw_str.contains('\\') {
        for seg in raw_str.split('\\') {
            if seg == ".." {
                return Err(SpacyError::InvalidInput(format!(
                    "Unsafe archive path traversal detected: '{raw_str}'."
                )));
            }
        }
    }
    if raw_path.is_absolute() {
        return Err(SpacyError::InvalidInput(format!(
            "Unsafe absolute path in archive entry: '{raw_str}'."
        )));
    }

    let mut clean = PathBuf::new();
    for comp in raw_path.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SpacyError::InvalidInput(format!(
                    "Unsafe archive path traversal detected: '{raw_str}'."
                )));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Empty archive entry path: '{raw_str}'."
        )));
    }
    Ok(clean)
}

/// Create a deterministic `.tar.gz` archive containing `src_dir` nested under `archive_root_name`.
///
/// Entries are sorted lexicographically by POSIX relative path, with normalized metadata
/// (`mtime = 0`, `uid = 0`, `gid = 0`, empty user/group names, fixed permissions) and a
/// zero-mtime gzip header so repeated runs produce byte-identical archives.
pub(crate) fn create_deterministic_targz(
    src_dir: &Path,
    archive_root_name: &str,
    out_file: &Path,
) -> Result<()> {
    if let Some(parent) = out_file.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }

    let mut rel_entries: Vec<(String, PathBuf, bool)> = Vec::new();
    collect_entries_for_tar(src_dir, src_dir, &mut rel_entries)?;
    rel_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let file = File::create(out_file)?;
    let gz = GzBuilder::new()
        .mtime(0)
        .write(file, Compression::default());
    let mut builder = tar::Builder::new(gz);

    // Emit root directory header deterministically.
    append_normalized_dir(&mut builder, archive_root_name)?;

    for (rel_posix, abs_path, is_dir) in rel_entries {
        let tar_path = format!("{archive_root_name}/{rel_posix}");
        if is_dir {
            append_normalized_dir(&mut builder, &tar_path)?;
        } else {
            let data = fs::read(&abs_path)?;
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_mtime(0);
            header.set_uid(0);
            header.set_gid(0);
            header.set_username("").map_err(SpacyError::Io)?;
            header.set_groupname("").map_err(SpacyError::Io)?;
            header.set_cksum();
            builder.append_data(&mut header, &tar_path, Cursor::new(data))?;
        }
    }

    let gz_writer = builder.into_inner()?;
    gz_writer.finish()?;
    Ok(())
}

fn append_normalized_dir<W: std::io::Write>(
    builder: &mut tar::Builder<W>,
    tar_path: &str,
) -> Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Directory);
    header.set_size(0);
    header.set_mode(0o755);
    header.set_mtime(0);
    header.set_uid(0);
    header.set_gid(0);
    header.set_username("").map_err(SpacyError::Io)?;
    header.set_groupname("").map_err(SpacyError::Io)?;
    header.set_cksum();
    builder.append_data(&mut header, tar_path, std::io::empty())?;
    Ok(())
}

fn collect_entries_for_tar(
    root: &Path,
    current: &Path,
    out: &mut Vec<(String, PathBuf, bool)>,
) -> Result<()> {
    let mut children = Vec::new();
    for entry in fs::read_dir(current)? {
        children.push(entry?.path());
    }
    children.sort();
    for path in children {
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            return Err(SpacyError::InvalidInput(format!(
                "Refusing to package symlink '{}'.",
                path.display()
            )));
        }
        let rel = path.strip_prefix(root).map_err(|err| {
            SpacyError::Internal(format!("Failed to compute relative path: {err}"))
        })?;
        let posix = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if meta.is_dir() {
            out.push((posix, path.clone(), true));
            collect_entries_for_tar(root, &path, out)?;
        } else if meta.is_file() {
            out.push((posix, path, false));
        }
    }
    Ok(())
}

/// Securely extract a `.tar.gz` byte payload into `dest_dir`, blocking Zip Slip path traversal,
/// all symlink/hardlink/special entries, and decompression bombs.
#[allow(dead_code)]
pub(crate) fn extract_targz_secure(bytes: &[u8], dest_dir: &Path) -> Result<()> {
    extract_targz_secure_with_limits(bytes, dest_dir, ArchiveExtractLimits::DEFAULT)
}

/// Securely extract a `.tar.gz` byte payload into `dest_dir` under explicit `limits`.
pub(crate) fn extract_targz_secure_with_limits(
    bytes: &[u8],
    dest_dir: &Path,
    limits: ArchiveExtractLimits,
) -> Result<()> {
    extract_targz_reader_secure_with_limits(Cursor::new(bytes), dest_dir, limits)
}

/// Securely extract a `.tar.gz` stream into `dest_dir` under explicit `limits`.
pub(crate) fn extract_targz_reader_secure_with_limits<R: Read>(
    reader: R,
    dest_dir: &Path,
    limits: ArchiveExtractLimits,
) -> Result<()> {
    fs::create_dir_all(dest_dir)?;
    let canonical_root = fs::canonicalize(dest_dir)?;
    let gz = GzDecoder::new(reader);
    let mut archive = tar::Archive::new(gz);

    let mut entry_count: usize = 0;
    let mut total_written: u64 = 0;

    let entries = archive.entries()?;
    for entry_res in entries {
        let entry = entry_res?;
        let entry_type = entry.header().entry_type();
        // Strictly reject symlinks, hardlinks, device nodes, and FIFOs.
        if entry_type.is_symlink()
            || entry_type.is_hard_link()
            || entry_type.is_character_special()
            || entry_type.is_block_special()
            || entry_type.is_fifo()
        {
            return Err(SpacyError::InvalidInput(format!(
                "Unsafe link or special file entry rejected in tar archive (type: {entry_type:?})."
            )));
        }
        if !entry_type.is_file() && !entry_type.is_dir() {
            // Skip benign PAX/GNU extended metadata headers.
            continue;
        }

        entry_count = entry_count.saturating_add(1);
        if entry_count > limits.max_entries {
            return Err(SpacyError::InvalidInput(format!(
                "Archive exceeds maximum entry count limit of {}.",
                limits.max_entries
            )));
        }

        let raw_path = entry.path()?.into_owned();
        let clean_rel = validate_archive_entry_path(&raw_path)?;
        let target = canonical_root.join(&clean_rel);

        if entry_type.is_dir() {
            fs::create_dir_all(&target)?;
            verify_within_root(&canonical_root, &target)?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
                verify_within_root(&canonical_root, parent)?;
            }
            let entry_label = clean_rel.display().to_string();
            copy_entry_with_limits(entry, &target, &entry_label, limits, &mut total_written)?;
        }
    }
    Ok(())
}

/// Securely extract a `.whl` / `.zip` byte payload into `dest_dir`, blocking Zip Slip path
/// traversal, Unix symlink entries, and decompression bombs.
#[allow(dead_code)]
pub(crate) fn extract_zip_secure(bytes: &[u8], dest_dir: &Path) -> Result<()> {
    extract_zip_secure_with_limits(bytes, dest_dir, ArchiveExtractLimits::DEFAULT)
}

/// Securely extract a `.whl` / `.zip` byte payload into `dest_dir` under explicit `limits`.
pub(crate) fn extract_zip_secure_with_limits(
    bytes: &[u8],
    dest_dir: &Path,
    limits: ArchiveExtractLimits,
) -> Result<()> {
    extract_zip_reader_secure_with_limits(Cursor::new(bytes), dest_dir, limits)
}

/// Securely extract a `.whl` / `.zip` seekable stream into `dest_dir` under explicit `limits`.
pub(crate) fn extract_zip_reader_secure_with_limits<R: Read + Seek>(
    reader: R,
    dest_dir: &Path,
    limits: ArchiveExtractLimits,
) -> Result<()> {
    fs::create_dir_all(dest_dir)?;
    let canonical_root = fs::canonicalize(dest_dir)?;
    let mut archive = zip::ZipArchive::new(reader)
        .map_err(|err| SpacyError::InvalidInput(format!("Invalid zip/wheel archive: {err}")))?;

    if archive.len() > limits.max_entries {
        return Err(SpacyError::InvalidInput(format!(
            "Zip archive entry count {} exceeds maximum entry limit of {}.",
            archive.len(),
            limits.max_entries
        )));
    }

    let mut total_written: u64 = 0;

    for idx in 0..archive.len() {
        let file = archive.by_index(idx).map_err(|err| {
            SpacyError::InvalidInput(format!("Failed to read zip entry {idx}: {err}"))
        })?;

        // Block Unix symlinks (S_IFLNK = 0o120000).
        if let Some(mode) = file.unix_mode()
            && (mode & 0o170_000) == 0o120_000
        {
            return Err(SpacyError::InvalidInput(format!(
                "Unsafe symlink entry '{}' rejected in zip archive.",
                file.name()
            )));
        }

        let raw_name = file.name().to_string();
        let enclosed = file.enclosed_name().ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "Unsafe path traversal entry '{raw_name}' rejected in zip archive."
            ))
        })?;
        let clean_rel = validate_archive_entry_path(&enclosed)?;
        let target = canonical_root.join(&clean_rel);

        if file.is_dir() || raw_name.ends_with('/') {
            fs::create_dir_all(&target)?;
            verify_within_root(&canonical_root, &target)?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
                verify_within_root(&canonical_root, parent)?;
            }
            copy_entry_with_limits(file, &target, &raw_name, limits, &mut total_written)?;
        }
    }
    Ok(())
}

fn copy_entry_with_limits<R: Read>(
    reader: R,
    target: &Path,
    entry_label: &str,
    limits: ArchiveExtractLimits,
    total_written: &mut u64,
) -> Result<()> {
    let remaining_total = limits.max_total_bytes.saturating_sub(*total_written);
    let max_allowed = limits.max_single_file_bytes.min(remaining_total);
    let mut limited = reader.take(max_allowed.saturating_add(1));
    let mut out = File::create(target)?;
    let mut buf = [0u8; EXTRACT_CHUNK_BYTES];
    let mut file_written: u64 = 0;

    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file_written = file_written.saturating_add(n as u64);
        let next_total = total_written.saturating_add(file_written);
        if file_written > limits.max_single_file_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "Archive entry '{entry_label}' exceeds maximum single-file uncompressed size of {} bytes.",
                limits.max_single_file_bytes
            )));
        }
        if next_total > limits.max_total_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "Archive total uncompressed size exceeds maximum limit of {} bytes at entry '{entry_label}'.",
                limits.max_total_bytes
            )));
        }
        out.write_all(&buf[..n])?;
    }

    *total_written = total_written.saturating_add(file_written);
    Ok(())
}

fn verify_within_root(canonical_root: &Path, path: &Path) -> Result<()> {
    let canonical_target = fs::canonicalize(path)?;
    if !canonical_target.starts_with(canonical_root) {
        return Err(SpacyError::InvalidInput(format!(
            "Archive extraction escaped destination root: '{}'.",
            canonical_target.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_cli_archive_{label}_{}_{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_targz(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut raw = Vec::new();
        {
            let gz = GzBuilder::new()
                .mtime(0)
                .write(&mut raw, Compression::default());
            let mut builder = tar::Builder::new(gz);
            for &(name, data) in files {
                let mut header = tar::Header::new_gnu();
                header.set_entry_type(tar::EntryType::Regular);
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_mtime(0);
                header.set_cksum();
                builder
                    .append_data(&mut header, name, Cursor::new(data))
                    .unwrap();
            }
            let gz_writer = builder.into_inner().unwrap();
            gz_writer.finish().unwrap();
        }
        raw
    }

    fn build_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for &(name, data) in files {
                writer.start_file(name, opts).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn targz_and_zip_enforce_entry_single_file_and_total_limits() {
        assert_eq!(MAX_ARCHIVE_ENTRIES, 10_000);
        assert_eq!(MAX_ARCHIVE_SINGLE_FILE_BYTES, 1024 * 1024 * 1024);
        assert_eq!(MAX_ARCHIVE_TOTAL_BYTES, 4 * 1024 * 1024 * 1024);

        let three_files = build_targz(&[("a.txt", b"aa"), ("b.txt", b"bb"), ("c.txt", b"cc")]);
        let three_zip = build_zip(&[("a.txt", b"aa"), ("b.txt", b"bb"), ("c.txt", b"cc")]);

        // 1. Entry count exceeded (> 2)
        let entry_limits = ArchiveExtractLimits {
            max_entries: 2,
            max_single_file_bytes: 1024,
            max_total_bytes: 4096,
        };
        let d1 = temp_dir("tar_entries");
        let err = extract_targz_secure_with_limits(&three_files, &d1, entry_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d1);

        let d2 = temp_dir("zip_entries");
        let err = extract_zip_secure_with_limits(&three_zip, &d2, entry_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d2);

        // 2. Single file uncompressed size exceeded (> 100 bytes)
        let big_payload = vec![b'A'; 256];
        let big_tar = build_targz(&[("big.bin", &big_payload)]);
        let big_zip = build_zip(&[("big.bin", &big_payload)]);
        let single_limits = ArchiveExtractLimits {
            max_entries: 10,
            max_single_file_bytes: 100,
            max_total_bytes: 4096,
        };
        let d3 = temp_dir("tar_single");
        let err = extract_targz_secure_with_limits(&big_tar, &d3, single_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d3);

        let d4 = temp_dir("zip_single");
        let err = extract_zip_secure_with_limits(&big_zip, &d4, single_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d4);

        // 3. Cumulative total uncompressed size exceeded (3 * 60 = 180 > 150)
        let medium = vec![b'B'; 60];
        let total_tar = build_targz(&[("1.bin", &medium), ("2.bin", &medium), ("3.bin", &medium)]);
        let total_zip = build_zip(&[("1.bin", &medium), ("2.bin", &medium), ("3.bin", &medium)]);
        let total_limits = ArchiveExtractLimits {
            max_entries: 10,
            max_single_file_bytes: 100,
            max_total_bytes: 150,
        };
        let d5 = temp_dir("tar_total");
        let err = extract_targz_secure_with_limits(&total_tar, &d5, total_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d5);

        let d6 = temp_dir("zip_total");
        let err = extract_zip_secure_with_limits(&total_zip, &d6, total_limits).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        let _ = fs::remove_dir_all(&d6);
    }
}
