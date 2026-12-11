//! Deterministic `.tar.gz` creation and Zip Slip-hardened `.tar.gz`/`.whl` extraction
//! (`DQ-224`, `DQ-225`, `DQ-226`).

use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};

use flate2::read::GzDecoder;
use flate2::{Compression, GzBuilder};
use spacy::error::{Result, SpacyError};

// DD:DQ-224 — Isolate tar and minimal deflate-flate2 zip archive codecs inside spacy-cli.
// DD:DQ-225 — Build deterministic .tar.gz sdists with lexicographical ordering and normalized header metadata.
// DD:DQ-226 — Strictly block path traversal (..), absolute paths, and symlink/hardlink Zip Slip attacks.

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
/// zero-mtime gzip header so repeated runs produce byte-identical archives (`DQ-225`).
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

/// Securely extract a `.tar.gz` byte payload into `dest_dir`, blocking Zip Slip path traversal
/// and all symlink/hardlink/special entries (`DQ-226`).
pub(crate) fn extract_targz_secure(bytes: &[u8], dest_dir: &Path) -> Result<()> {
    fs::create_dir_all(dest_dir)?;
    let canonical_root = fs::canonicalize(dest_dir)?;
    let gz = GzDecoder::new(Cursor::new(bytes));
    let mut archive = tar::Archive::new(gz);

    let entries = archive.entries()?;
    for entry_res in entries {
        let mut entry = entry_res?;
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
            let mut content = Vec::new();
            entry.read_to_end(&mut content)?;
            fs::write(&target, content)?;
        }
    }
    Ok(())
}

/// Securely extract a `.whl` / `.zip` byte payload into `dest_dir`, blocking Zip Slip path
/// traversal and Unix symlink entries (`DQ-226`).
pub(crate) fn extract_zip_secure(bytes: &[u8], dest_dir: &Path) -> Result<()> {
    fs::create_dir_all(dest_dir)?;
    let canonical_root = fs::canonicalize(dest_dir)?;
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
        .map_err(|err| SpacyError::InvalidInput(format!("Invalid zip/wheel archive: {err}")))?;

    for idx in 0..archive.len() {
        let mut file = archive.by_index(idx).map_err(|err| {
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
            let mut content = Vec::new();
            file.read_to_end(&mut content)?;
            fs::write(&target, content)?;
        }
    }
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
