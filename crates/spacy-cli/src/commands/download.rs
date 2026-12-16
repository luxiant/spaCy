//! `spacy download` subcommand with `compatibility.json` lookup, `--direct` modes, Zip Slip
//! protection, staged atomic installation, and `default_models_dir()` integration (`DQ-224`, `DQ-226`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use spacy::LanguageMeta;
use spacy::config::Config;
use spacy::error::{Result, SpacyError};
use spacy::serde::{json_loads, read_json};
use spacy::util::default_models_dir;

use crate::cli_io::CliIo;
use crate::commands::archive::{
    ArchiveExtractLimits, extract_targz_secure_with_limits, extract_zip_secure_with_limits,
};
use crate::commands::http::{
    HttpTransport, MAX_ARCHIVE_DOWNLOAD_BYTES, MAX_METADATA_BYTES, UreqHttpTransport,
};
use crate::commands::package::validate_package_meta;

// DD:DQ-224 — Perform HTTPS model downloads through the private HttpTransport trait backed by ureq.
// DD:DQ-226 — Verify compatibility.json, enforce secure Zip Slip-free extraction, stage-validate config.cfg/meta.json, and install atomically.
// DD:DQ-349 — Enforce metadata/archive HTTP byte caps and RAII staging directory cleanup on any extraction or installation failure.

/// Default spaCy minor compatibility version matching upstream spaCy 3.8 wire format.
pub const DEFAULT_SPACY_COMPAT_VERSION: &str = "3.8";
/// Upstream `explosion/spacy-models` compatibility table URL.
pub const DEFAULT_COMPATIBILITY_URL: &str =
    "https://raw.githubusercontent.com/explosion/spacy-models/master/compatibility.json";
/// Upstream `explosion/spacy-models` release download base URL.
pub const DEFAULT_DOWNLOAD_URL: &str =
    "https://github.com/explosion/spacy-models/releases/download";
/// Legacy v2 model shortcuts mapped to v3 package names (matching `OLD_MODEL_SHORTCUTS`).
pub const OLD_MODEL_SHORTCUTS: &[(&str, &str)] = &[
    ("en", "en_core_web_sm"),
    ("de", "de_core_news_sm"),
    ("es", "es_core_news_sm"),
    ("pt", "pt_core_news_sm"),
    ("fr", "fr_core_news_sm"),
    ("it", "it_core_news_sm"),
    ("nl", "nl_core_news_sm"),
    ("el", "el_core_news_sm"),
    ("nb", "nb_core_news_sm"),
    ("lt", "lt_core_news_sm"),
    ("xx", "xx_ent_wiki_sm"),
];

const SDIST_SUFFIX: &str = ".tar.gz";
const WHEEL_SUFFIX: &str = "-py3-none-any.whl";

static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Arguments for `spacy download`.
#[derive(Debug, Clone)]
pub struct DownloadArgs {
    /// Model package name (or `<name>-<ver>`, URL, or local archive path when `--direct` is set).
    pub model: String,
    /// Download directly by versioned name, HTTP(S) URL, or local archive path (`-d` / `-D`).
    pub direct: bool,
    /// Prefer/require `.tar.gz` sdist archive (`-S`, already preferred by default in Rust CLI).
    pub sdist: bool,
    /// Prefer `.whl` archive instead of `.tar.gz`.
    pub wheel: bool,
    /// Optional custom download base URL (`-U` / `--url` / `--download-url`).
    pub download_url: Option<String>,
    /// Optional custom `compatibility.json` URL (for mirrors or offline tests).
    pub compatibility_url: Option<String>,
    /// Optional spaCy minor compatibility version override (default `"3.8"`).
    pub spacy_version: Option<String>,
    /// Optional explicit installation directory overriding `SPACY_MODEL_DIR` and `default_models_dir()`.
    pub install_dir: Option<PathBuf>,
}

/// Resolved download metadata returned for `spacy info --url` and `spacy download`.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedModelUrl {
    pub(crate) model_name: String,
    pub(crate) version: String,
    pub(crate) download_url: String,
    pub(crate) fallback_wheel_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CompatibilityTable {
    spacy: BTreeMap<String, BTreeMap<String, Vec<String>>>,
}

/// Resolve the installation root directory according to `DQ-226`:
/// `--install-dir` -> `SPACY_MODEL_DIR` -> `spacy::util::default_models_dir()`.
pub fn resolve_install_root(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir.to_path_buf());
    }
    if let Some(env_dir) = std::env::var_os("SPACY_MODEL_DIR")
        && !env_dir.is_empty()
    {
        return Ok(PathBuf::from(env_dir));
    }
    default_models_dir().ok_or_else(|| {
        SpacyError::InvalidInput(String::from(
            "Cannot determine default model installation directory (neither --install-dir, SPACY_MODEL_DIR, nor HOME/LOCALAPPDATA is set).",
        ))
    })
}

/// Resolve the compatible latest download URL for `model` via `compatibility.json`.
pub(crate) fn resolve_model_url_info(
    model: &str,
    spacy_version: &str,
    compatibility_url: Option<&str>,
    download_base_url: Option<&str>,
    prefer_wheel: bool,
) -> Result<ResolvedModelUrl> {
    let transport = UreqHttpTransport::new();
    resolve_model_url_with_transport(
        &transport,
        model,
        spacy_version,
        compatibility_url,
        download_base_url,
        prefer_wheel,
    )
}

fn resolve_model_url_with_transport(
    transport: &dyn HttpTransport,
    model: &str,
    spacy_version: &str,
    compatibility_url: Option<&str>,
    download_base_url: Option<&str>,
    prefer_wheel: bool,
) -> Result<ResolvedModelUrl> {
    let resolved_name = resolve_shortcut_name(model).unwrap_or(model).to_string();
    let compat_url = compatibility_url.unwrap_or(DEFAULT_COMPATIBILITY_URL);
    let raw_bytes = transport.get_metadata_bytes(compat_url)?;
    if (raw_bytes.len() as u64) > MAX_METADATA_BYTES {
        return Err(SpacyError::InvalidInput(format!(
            "Metadata payload from '{compat_url}' exceeds maximum size limit of {MAX_METADATA_BYTES} bytes."
        )));
    }
    let raw_str = String::from_utf8(raw_bytes).map_err(|err| SpacyError::Serialization {
        format: "json",
        message: format!("compatibility.json is not valid UTF-8: {err}"),
    })?;
    let table: CompatibilityTable = json_loads(&raw_str)?;
    let version_map = table.spacy.get(spacy_version).ok_or_else(|| {
        SpacyError::InvalidInput(format!(
            "No compatible packages found for spaCy v{spacy_version} in compatibility table."
        ))
    })?;
    let versions = version_map.get(&resolved_name).ok_or_else(|| {
        SpacyError::InvalidInput(format!(
            "No compatible package found for '{resolved_name}' (spaCy v{spacy_version})."
        ))
    })?;
    let latest_version = versions.first().ok_or_else(|| {
        SpacyError::InvalidInput(format!(
            "Compatibility entry for '{resolved_name}' (spaCy v{spacy_version}) lists no versions."
        ))
    })?;

    let base = download_base_url
        .unwrap_or(DEFAULT_DOWNLOAD_URL)
        .trim_end_matches('/');
    let sdist_url = build_release_url(base, &resolved_name, latest_version, false);
    let wheel_url = build_release_url(base, &resolved_name, latest_version, true);

    if prefer_wheel {
        Ok(ResolvedModelUrl {
            model_name: resolved_name,
            version: latest_version.clone(),
            download_url: wheel_url,
            fallback_wheel_url: Some(sdist_url),
        })
    } else {
        Ok(ResolvedModelUrl {
            model_name: resolved_name,
            version: latest_version.clone(),
            download_url: sdist_url,
            fallback_wheel_url: Some(wheel_url),
        })
    }
}

/// Execute `spacy download`.
pub fn run_download(args: &DownloadArgs, io: &CliIo) -> Result<()> {
    let transport = UreqHttpTransport::new();
    run_download_with_transport(args, &transport, io)
}

pub(crate) fn run_download_with_transport(
    args: &DownloadArgs,
    transport: &dyn HttpTransport,
    io: &CliIo,
) -> Result<()> {
    let install_root = resolve_install_root(args.install_dir.as_deref())?;
    fs::create_dir_all(&install_root)?;

    let (archive_bytes, is_zip, hint_name) = if args.direct {
        fetch_direct_archive(args, transport, io)?
    } else {
        if let Some(full) = resolve_shortcut_name(&args.model) {
            io.eprintln(&format!(
                "Warning: Model shortcut '{}' is deprecated as of spaCy v3.0. Using '{}' instead.",
                args.model, full
            ))?;
        }
        let compat_ver = args
            .spacy_version
            .as_deref()
            .unwrap_or(DEFAULT_SPACY_COMPAT_VERSION);
        let resolved = resolve_model_url_with_transport(
            transport,
            &args.model,
            compat_ver,
            args.compatibility_url.as_deref(),
            args.download_url.as_deref(),
            args.wheel,
        )?;
        io.println(&format!(
            "Downloading '{}' v{} from '{}'...",
            resolved.model_name, resolved.version, resolved.download_url
        ))?;
        match transport.get_archive_bytes(&resolved.download_url) {
            Ok(bytes) => (
                bytes,
                resolved.download_url.ends_with(".whl") || resolved.download_url.ends_with(".zip"),
                Some(resolved.model_name),
            ),
            Err(primary_err) => {
                if !args.sdist
                    && let Some(fallback) = resolved.fallback_wheel_url
                {
                    io.eprintln(&format!(
                        "Primary archive unavailable ({primary_err}); falling back to '{fallback}'..."
                    ))?;
                    let bytes = transport.get_archive_bytes(&fallback)?;
                    (
                        bytes,
                        fallback.ends_with(".whl") || fallback.ends_with(".zip"),
                        Some(resolved.model_name),
                    )
                } else {
                    return Err(primary_err);
                }
            }
        }
    };

    let installed_name =
        stage_validate_and_install(&archive_bytes, is_zip, &install_root, hint_name.as_deref())?;

    io.println(&format!(
        "Download and installation successful: '{}' installed in '{}'.",
        installed_name,
        install_root.display()
    ))?;
    Ok(())
}

fn fetch_direct_archive(
    args: &DownloadArgs,
    transport: &dyn HttpTransport,
    io: &CliIo,
) -> Result<(Vec<u8>, bool, Option<String>)> {
    let target = args.model.as_str();

    // Case 1: Direct HTTP(S) URL.
    if target.starts_with("http://") || target.starts_with("https://") {
        io.println(&format!("Downloading directly from '{target}'..."))?;
        let bytes = transport.get_archive_bytes(target)?;
        let is_zip = target.ends_with(".whl") || target.ends_with(".zip");
        return Ok((bytes, is_zip, None));
    }

    // Case 2: Existing local archive file path.
    let local_path = Path::new(target);
    if local_path.is_file() {
        let meta = fs::metadata(local_path)?;
        if meta.len() > MAX_ARCHIVE_DOWNLOAD_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "Local archive '{}' ({} bytes) exceeds maximum archive size limit of {MAX_ARCHIVE_DOWNLOAD_BYTES} bytes.",
                local_path.display(),
                meta.len()
            )));
        }
        io.println(&format!(
            "Installing directly from local archive '{}'...",
            local_path.display()
        ))?;
        let bytes = fs::read(local_path)?;
        let is_zip = target.ends_with(".whl") || target.ends_with(".zip");
        return Ok((bytes, is_zip, None));
    }

    // Case 3: Versioned model name `<model_name>-<version>` (reject path separators).
    if target.contains('/') || target.contains('\\') {
        return Err(SpacyError::InvalidInput(format!(
            "Cannot download model '{target}': local file does not exist and model names cannot contain path separators."
        )));
    }
    let Some((model_name, version)) = target.rsplit_once('-') else {
        return Err(SpacyError::InvalidInput(format!(
            "Invalid --direct model specification '{target}': expected '<model_name>-<version>', an HTTP(S) URL, or an existing local archive path."
        )));
    };
    if model_name.is_empty() || version.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Invalid --direct model specification '{target}': empty name or version."
        )));
    }

    let base = args
        .download_url
        .as_deref()
        .unwrap_or(DEFAULT_DOWNLOAD_URL)
        .trim_end_matches('/');
    let primary_url = build_release_url(base, model_name, version, args.wheel);
    let fallback_url = build_release_url(base, model_name, version, !args.wheel);

    io.println(&format!(
        "Downloading '{model_name}' v{version} directly from '{primary_url}'..."
    ))?;
    match transport.get_archive_bytes(&primary_url) {
        Ok(bytes) => Ok((
            bytes,
            primary_url.ends_with(".whl"),
            Some(model_name.to_string()),
        )),
        Err(primary_err) => {
            if !args.sdist {
                let bytes = transport.get_archive_bytes(&fallback_url)?;
                Ok((
                    bytes,
                    fallback_url.ends_with(".whl"),
                    Some(model_name.to_string()),
                ))
            } else {
                Err(primary_err)
            }
        }
    }
}

/// RAII cleanup guard ensuring temporary staging directories are removed on error unwind.
struct TempStagingGuard {
    path: PathBuf,
    armed: bool,
}

impl TempStagingGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempStagingGuard {
    fn drop(&mut self) {
        if self.armed && self.path.exists() && fs::remove_dir_all(&self.path).is_err() {
            // Best-effort cleanup during error unwind; primary error is already propagating.
        }
    }
}

fn stage_validate_and_install(
    archive_bytes: &[u8],
    is_zip: bool,
    install_root: &Path,
    hint_name: Option<&str>,
) -> Result<String> {
    stage_validate_and_install_with_limits(
        archive_bytes,
        is_zip,
        install_root,
        hint_name,
        ArchiveExtractLimits::DEFAULT,
    )
}

fn stage_validate_and_install_with_limits(
    archive_bytes: &[u8],
    is_zip: bool,
    install_root: &Path,
    hint_name: Option<&str>,
    limits: ArchiveExtractLimits,
) -> Result<String> {
    let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
    let staging_dir = install_root.join(format!(
        ".spacy_download_stage_{}_{}",
        std::process::id(),
        seq
    ));
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir)?;
    }
    let mut staging_guard = TempStagingGuard::new(staging_dir);

    let staged_final_path = install_root.join(format!(
        ".spacy_install_ready_{}_{}",
        std::process::id(),
        seq
    ));
    if staged_final_path.exists() {
        fs::remove_dir_all(&staged_final_path)?;
    }
    let mut staged_final_guard = TempStagingGuard::new(staged_final_path);

    if is_zip {
        extract_zip_secure_with_limits(archive_bytes, staging_guard.path(), limits)?;
    } else {
        extract_targz_secure_with_limits(archive_bytes, staging_guard.path(), limits)?;
    }

    let payload_dir = locate_extracted_model_dir(staging_guard.path())?;
    let cfg_path = payload_dir.join("config.cfg");
    let meta_path = payload_dir.join("meta.json");
    if !cfg_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!(
                "Downloaded archive is missing required config.cfg at '{}'.",
                payload_dir.display()
            ),
        ));
    }
    if !meta_path.is_file() {
        return Err(SpacyError::InvalidInput(format!(
            "Downloaded archive is missing required meta.json at '{}'.",
            payload_dir.display()
        )));
    }

    // Validate config.cfg syntax and meta.json required fields before installing.
    let _cfg = Config::from_file(&cfg_path)?;
    let meta: LanguageMeta = read_json(&meta_path)?;
    validate_package_meta(&meta)?;

    let pkg_name = if meta.name.starts_with(&format!("{}_", meta.lang)) {
        meta.name.clone()
    } else if let Some(hint) = hint_name
        && !hint.is_empty()
    {
        hint.to_string()
    } else {
        format!("{}_{}", meta.lang, meta.name)
    };
    let versioned_dir_name = format!("{pkg_name}-{}", meta.version);

    // Assemble final clean staged target matching spacy::load resolution:
    // <install_root>/<pkg_name>/meta.json + <install_root>/<pkg_name>/<pkg_name>-<version>/config.cfg
    let nested_target = staged_final_guard.path().join(&versioned_dir_name);
    copy_tree(&payload_dir, &nested_target)?;
    fs::copy(&meta_path, staged_final_guard.path().join("meta.json"))?;

    let dest_dir = install_root.join(&pkg_name);
    let backup_dir = install_root.join(format!(
        ".spacy_install_backup_{}_{}",
        std::process::id(),
        seq
    ));
    let had_existing = dest_dir.exists();
    if had_existing {
        if backup_dir.exists() {
            fs::remove_dir_all(&backup_dir)?;
        }
        fs::rename(&dest_dir, &backup_dir)?;
    }

    match fs::rename(staged_final_guard.path(), &dest_dir) {
        Ok(()) => {
            staged_final_guard.disarm();
            if had_existing && backup_dir.exists() {
                fs::remove_dir_all(&backup_dir)?;
            }
            if staging_guard.path().exists() {
                fs::remove_dir_all(staging_guard.path())?;
                staging_guard.disarm();
            }
            Ok(pkg_name)
        }
        Err(err) => {
            // Roll back previous installation if rename failed.
            if had_existing
                && backup_dir.exists()
                && !dest_dir.exists()
                && let Err(rb_err) = fs::rename(&backup_dir, &dest_dir)
            {
                return Err(SpacyError::Io(rb_err));
            }
            Err(SpacyError::Io(err))
        }
    }
}

/// Find the extracted directory containing both `config.cfg` and `meta.json` (up to depth 4).
fn locate_extracted_model_dir(root: &Path) -> Result<PathBuf> {
    let mut candidates = Vec::new();
    find_model_dirs_recursive(root, 0, 4, &mut candidates)?;
    candidates.sort();
    candidates.into_iter().next().ok_or_else(|| {
        SpacyError::InvalidInput(String::from(
            "Downloaded archive does not contain a valid spaCy pipeline directory (missing config.cfg and meta.json).",
        ))
    })
}

fn find_model_dirs_recursive(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    if dir.join("config.cfg").is_file() && dir.join("meta.json").is_file() {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    if depth >= max_depth {
        return Ok(());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?.path());
    }
    entries.sort();
    for path in entries {
        if path.is_dir() {
            find_model_dirs_recursive(&path, depth + 1, max_depth, out)?;
        }
    }
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    let mut entries = Vec::new();
    for entry in fs::read_dir(src)? {
        entries.push(entry?.path());
    }
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name() else {
            continue;
        };
        let target = dst.join(name);
        if path.is_dir() {
            copy_tree(&path, &target)?;
        } else if path.is_file() {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

fn build_release_url(base: &str, model_name: &str, version: &str, wheel: bool) -> String {
    let suffix = if wheel { WHEEL_SUFFIX } else { SDIST_SUFFIX };
    format!("{base}/{model_name}-{version}/{model_name}-{version}{suffix}")
}

#[must_use]
pub(crate) fn resolve_shortcut_name(name: &str) -> Option<&'static str> {
    OLD_MODEL_SHORTCUTS
        .iter()
        .find(|&&(short, _)| short == name)
        .map(|&(_, full)| full)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::time::Duration;

    use flate2::{Compression, GzBuilder};

    struct OversizedMetadataTransport;

    impl HttpTransport for OversizedMetadataTransport {
        fn get_bytes_with_limit(
            &self,
            _url: &str,
            _max_bytes: u64,
            _timeout: Duration,
        ) -> Result<Vec<u8>> {
            Ok(vec![b' '; (MAX_METADATA_BYTES as usize) + 1])
        }
    }

    #[test]
    fn download_rejects_oversized_metadata_and_cleans_staging_on_limit_failure() {
        let err = resolve_model_url_with_transport(
            &OversizedMetadataTransport,
            "en_core_web_sm",
            DEFAULT_SPACY_COMPAT_VERSION,
            Some("http://localhost/compatibility.json"),
            None,
            false,
        )
        .unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        // Build a small tar.gz exceeding an injected 32-byte limit and verify staging cleanup.
        let mut tar_gz = Vec::new();
        {
            let gz = GzBuilder::new()
                .mtime(0)
                .write(&mut tar_gz, Compression::default());
            let mut builder = tar::Builder::new(gz);
            let data = vec![b'Z'; 128];
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_mtime(0);
            header.set_cksum();
            builder
                .append_data(&mut header, "pkg/payload.bin", Cursor::new(&data))
                .unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }

        let root =
            std::env::temp_dir().join(format!("spacy_cli_download_cleanup_{}", std::process::id()));
        if root.exists() {
            fs::remove_dir_all(&root).unwrap();
        }
        fs::create_dir_all(&root).unwrap();

        let err = stage_validate_and_install_with_limits(
            &tar_gz,
            false,
            &root,
            Some("en_test_pkg"),
            ArchiveExtractLimits {
                max_entries: 10,
                max_single_file_bytes: 32,
                max_total_bytes: 64,
            },
        )
        .unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        let remaining: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert!(
            remaining.is_empty(),
            "expected all staging directories to be cleaned up on failure, found: {remaining:?}"
        );
        let _ = fs::remove_dir_all(&root);
    }
}
