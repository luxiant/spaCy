//! `spacy download` subcommand with official `compatibility.json` lookup, `--direct` modes,
//! `--community` multilingual model registry discovery/filtering/streaming SHA-256 verification,
//! Zip Slip protection, staged atomic installation, and `default_models_dir()` integration.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Deserialize;
use spacy::LanguageMeta;
use spacy::config::Config;
use spacy::error::{Result, SpacyError};
use spacy::serde::{json_loads, read_json};
use spacy::util::default_models_dir;
use spacy_community_pipeline::index::is_loopback_http_url;
use spacy_community_pipeline::{
    CommunityModelEntry, CommunityRegistry, ModelOrigin, RegistryFilter,
};

use crate::cli_io::CliIo;
use crate::commands::archive::{
    ArchiveExtractLimits, extract_targz_reader_secure_with_limits,
    extract_targz_secure_with_limits, extract_zip_reader_secure_with_limits,
    extract_zip_secure_with_limits,
};
use crate::commands::http::{
    HttpTransport, MAX_ARCHIVE_DOWNLOAD_BYTES, MAX_METADATA_BYTES, UreqHttpTransport,
};
use crate::commands::package::validate_package_meta;

// DD:DQ-224 — Perform HTTPS model downloads through the private HttpTransport trait backed by ureq.
// DD:DQ-226 — Verify compatibility.json, enforce secure Zip Slip-free extraction, stage-validate config.cfg/meta.json, and install atomically.
// DD:DQ-349 — Enforce metadata/archive HTTP byte caps and RAII staging directory cleanup on any extraction or installation failure.
// DD:DQ-351 — Clean up both staging and staged_final directories via RAII guards on any extraction or validation unwind.
// DD:DQ-379 — Support --community, --list, 4 filters (--lang, --commercial-only, --origin, --component), --registry-url, and --offline.
// DD:DQ-380 — Query canonical GitHub Raw community-models/registry.json first and never silently fall back to bundled snapshot on failure.
// DD:DQ-381 — Stream community archives to a temp file, pre-verify SHA-256 and size_bytes before extraction, and report license/provenance/features.

/// Default spaCy minor compatibility version matching upstream spaCy 3.8 wire format.
pub const DEFAULT_SPACY_COMPAT_VERSION: &str = "3.8";
/// Upstream `explosion/spacy-models` compatibility table URL.
pub const DEFAULT_COMPATIBILITY_URL: &str =
    "https://raw.githubusercontent.com/explosion/spacy-models/master/compatibility.json";
/// Upstream `explosion/spacy-models` release download base URL.
pub const DEFAULT_DOWNLOAD_URL: &str =
    "https://github.com/explosion/spacy-models/releases/download";
/// Canonical GitHub Raw URL for `community-models/registry.json`.
pub const DEFAULT_COMMUNITY_REGISTRY_URL: &str =
    "https://raw.githubusercontent.com/luxiant/spacy/main/community-models/registry.json";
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

/// Arguments for `spacy-resf download`.
#[derive(Debug, Clone, Default)]
pub struct DownloadArgs {
    /// Model package name (or `<name>-<ver>`, URL, or local archive path when `--direct` is set; omitted with `--community --list`).
    pub model: Option<String>,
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
    /// Query or install from `community-models/registry.json`.
    pub community: bool,
    /// List available community models in a deterministic table (`--community` required).
    pub list: bool,
    /// Filter community model list by ISO language code (`--community --list` required).
    pub lang: Option<String>,
    /// Filter community model list to commercially usable weights (`--community --list` required).
    pub commercial_only: bool,
    /// Filter community model list by origin (`"mirrored"` or `"cleanroom"`; `--community --list` required).
    pub origin: Option<String>,
    /// Filter community model list by required component name (`--community --list` required).
    pub component: Option<String>,
    /// Optional custom URL for `community-models/registry.json` (`--community` required).
    pub registry_url: Option<String>,
    /// Use embedded `CommunityRegistry::bundled_snapshot()` without network access (`--community --list` only).
    pub offline: bool,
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

/// Resolve the model installation root directory in priority order:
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

/// Execute `spacy-resf download`.
pub fn run_download(args: &DownloadArgs, io: &CliIo) -> Result<()> {
    let transport = UreqHttpTransport::new();
    run_download_with_transport(args, &transport, io)
}

pub(crate) fn run_download_with_transport(
    args: &DownloadArgs,
    transport: &dyn HttpTransport,
    io: &CliIo,
) -> Result<()> {
    validate_download_flags(args)?;

    if args.community {
        return run_community_download_with_transport(args, transport, io);
    }

    let Some(model) = args.model.as_deref() else {
        return Err(SpacyError::InvalidInput(String::from(
            "Missing required <MODEL> argument for download.",
        )));
    };

    let install_root = resolve_install_root(args.install_dir.as_deref())?;
    fs::create_dir_all(&install_root)?;

    let (archive_bytes, is_zip, hint_name) = if args.direct {
        fetch_direct_archive(args, model, transport, io)?
    } else {
        if let Some(full) = resolve_shortcut_name(model) {
            io.eprintln(&format!(
                "Warning: Model shortcut '{model}' is deprecated as of spaCy v3.0. Using '{full}' instead."
            ))?;
        }
        let compat_ver = args
            .spacy_version
            .as_deref()
            .unwrap_or(DEFAULT_SPACY_COMPAT_VERSION);
        let resolved = resolve_model_url_with_transport(
            transport,
            model,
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

fn validate_download_flags(args: &DownloadArgs) -> Result<()> {
    if !args.community {
        if args.list {
            return Err(SpacyError::InvalidInput(String::from(
                "Option '--list' requires '--community'.",
            )));
        }
        if args.lang.is_some()
            || args.commercial_only
            || args.origin.is_some()
            || args.component.is_some()
        {
            return Err(SpacyError::InvalidInput(String::from(
                "Community filter options (--lang, --commercial-only, --origin, --component) require '--community --list'.",
            )));
        }
        if args.registry_url.is_some() {
            return Err(SpacyError::InvalidInput(String::from(
                "Option '--registry-url' requires '--community'.",
            )));
        }
        if args.offline {
            return Err(SpacyError::InvalidInput(String::from(
                "Option '--offline' requires '--community --list'.",
            )));
        }
        if args
            .model
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
        {
            return Err(SpacyError::InvalidInput(String::from(
                "Missing required <MODEL> argument for download.",
            )));
        }
        return Ok(());
    }

    // --community mode validation:
    if args.direct
        || args.sdist
        || args.wheel
        || args.download_url.is_some()
        || args.compatibility_url.is_some()
        || args.spacy_version.is_some()
    {
        return Err(SpacyError::InvalidInput(String::from(
            "Official spacy-models flags (--direct, --sdist, --wheel, --download-url, --compatibility-url, --spacy-version) cannot be combined with '--community'.",
        )));
    }

    if args.list {
        if args.model.is_some() {
            return Err(SpacyError::InvalidInput(String::from(
                "Cannot combine a <MODEL> download target with '--community --list'; omit <MODEL> or use --lang / --component to filter.",
            )));
        }
        if args.offline && args.registry_url.is_some() {
            return Err(SpacyError::InvalidInput(String::from(
                "Cannot combine '--offline' with '--registry-url'.",
            )));
        }
    } else {
        if args.offline {
            return Err(SpacyError::InvalidInput(String::from(
                "Option '--offline' is only valid with '--community --list' for inspecting the bundled registry snapshot.",
            )));
        }
        if args.lang.is_some()
            || args.commercial_only
            || args.origin.is_some()
            || args.component.is_some()
        {
            return Err(SpacyError::InvalidInput(String::from(
                "Filter options (--lang, --commercial-only, --origin, --component) require '--community --list'.",
            )));
        }
        if args
            .model
            .as_deref()
            .map(str::trim)
            .is_none_or(str::is_empty)
        {
            return Err(SpacyError::InvalidInput(String::from(
                "Missing required <MODEL> identifier for 'spacy-resf download --community <MODEL>'.",
            )));
        }
    }

    Ok(())
}

fn load_community_registry(
    args: &DownloadArgs,
    transport: &dyn HttpTransport,
) -> Result<CommunityRegistry> {
    if args.offline {
        return CommunityRegistry::bundled_snapshot();
    }
    let url = args
        .registry_url
        .as_deref()
        .unwrap_or(DEFAULT_COMMUNITY_REGISTRY_URL);
    let raw_bytes = transport.get_community_registry_bytes(url)?;
    if (raw_bytes.len() as u64) > MAX_METADATA_BYTES {
        return Err(SpacyError::InvalidInput(format!(
            "Community registry payload from '{url}' exceeds maximum metadata size limit of {MAX_METADATA_BYTES} bytes."
        )));
    }
    let raw_str = String::from_utf8(raw_bytes).map_err(|err| SpacyError::Serialization {
        format: "json",
        message: format!("community registry.json is not valid UTF-8: {err}"),
    })?;
    if is_loopback_http_url(url) {
        CommunityRegistry::from_str_for_testing(&raw_str)
    } else {
        CommunityRegistry::from_str(&raw_str)
    }
}

fn run_community_download_with_transport(
    args: &DownloadArgs,
    transport: &dyn HttpTransport,
    io: &CliIo,
) -> Result<()> {
    let parsed_origin = match args.origin.as_deref() {
        Some(raw) => Some(ModelOrigin::parse(raw)?),
        None => None,
    };

    let registry = load_community_registry(args, transport)?;

    if args.list {
        let filter = RegistryFilter {
            lang: args.lang.clone(),
            origin: parsed_origin,
            commercial_only: args.commercial_only,
            runtime_tier: None,
            component: args.component.clone(),
        };
        let entries = registry.filter(&filter);
        print_community_model_table(&entries, io)?;
        return Ok(());
    }

    let Some(model_query) = args.model.as_deref() else {
        return Err(SpacyError::InvalidInput(String::from(
            "Missing required <MODEL> identifier for community download.",
        )));
    };

    let entry = registry.resolve_model(model_query)?;
    let install_root = resolve_install_root(args.install_dir.as_deref())?;

    let seq = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_archive_path = std::env::temp_dir().join(format!(
        ".spacy_community_archive_{}_{}.part",
        std::process::id(),
        seq
    ));
    if temp_archive_path.exists() {
        fs::remove_file(&temp_archive_path)?;
    }
    let mut temp_file_guard = TempFileGuard::new(temp_archive_path);

    io.println(&format!(
        "Downloading community model '{}' (v{}, {}) from '{}'...",
        entry.id,
        entry.version,
        entry.origin.as_str(),
        entry.mirror.url
    ))?;

    let (computed_sha256, downloaded_bytes) =
        transport.stream_archive_to_file_with_sha256(&entry.mirror.url, temp_file_guard.path())?;

    if downloaded_bytes != entry.mirror.size_bytes {
        temp_file_guard.cleanup_now();
        return Err(SpacyError::InvalidInput(format!(
            "Archive size mismatch for community model '{}': expected {} bytes, downloaded {} bytes. Temporary file deleted without extraction.",
            entry.id, entry.mirror.size_bytes, downloaded_bytes
        )));
    }
    if computed_sha256 != entry.mirror.sha256 {
        temp_file_guard.cleanup_now();
        return Err(SpacyError::InvalidInput(format!(
            "SHA-256 checksum mismatch for community model '{}': expected {}, computed {}. Temporary file deleted without extraction.",
            entry.id, entry.mirror.sha256, computed_sha256
        )));
    }

    let created_install_root = !install_root.exists();
    fs::create_dir_all(&install_root)?;
    let is_zip = entry.mirror.url.ends_with(".whl") || entry.mirror.url.ends_with(".zip");
    let pkg_hint = entry.package_name();

    let installed_name = match stage_validate_and_install_from_file(
        temp_file_guard.path(),
        is_zip,
        &install_root,
        Some(&pkg_hint),
        ArchiveExtractLimits::DEFAULT,
    ) {
        Ok(name) => name,
        Err(err) => {
            temp_file_guard.cleanup_now();
            if created_install_root && fs::remove_dir(&install_root).is_err() {
                // Keep install_root only if it already contained other entries.
            }
            return Err(err);
        }
    };
    temp_file_guard.cleanup_now();

    print_community_install_notice(entry, &installed_name, &install_root, io)?;
    Ok(())
}

fn print_community_model_table(entries: &[&CommunityModelEntry], io: &CliIo) -> Result<()> {
    io.println(&format!(
        "{:<28} {:<5} {:<8} {:<10} {:<24} {:<18} {:<10} {:>10}",
        "ID", "LANG", "VERSION", "ORIGIN", "COMPONENTS", "LICENSE", "COMMERCIAL", "SIZE"
    ))?;
    io.println(&"-".repeat(120))?;

    if entries.is_empty() {
        io.println("No community models matched the specified criteria (0 models).")?;
        return Ok(());
    }

    for entry in entries {
        let components = if entry.pipeline.is_empty() {
            String::from("(none)")
        } else {
            entry.pipeline.join(",")
        };
        let commercial = if entry.commercial_use { "yes" } else { "no" };
        let size_label = format_archive_size(entry.mirror.size_bytes);
        io.println(&format!(
            "{:<28} {:<5} {:<8} {:<10} {:<24} {:<18} {:<10} {:>10}",
            entry.id,
            entry.lang,
            entry.version,
            entry.origin.as_str(),
            components,
            entry.license,
            commercial,
            size_label
        ))?;
    }
    io.println(&format!("Total: {} community model(s).", entries.len()))?;
    Ok(())
}

fn print_community_install_notice(
    entry: &CommunityModelEntry,
    installed_name: &str,
    install_root: &Path,
    io: &CliIo,
) -> Result<()> {
    io.println(&format!(
        "Download and installation successful: '{}' installed in '{}'.",
        installed_name,
        install_root.display()
    ))?;
    io.println("=== Community Model Attribution & License Notice ===")?;
    io.println(&format!("  Model ID:          {}", entry.id))?;
    io.println(&format!("  Origin:            {}", entry.origin.as_str()))?;
    io.println(&format!("  Author:            {}", entry.provenance.author))?;
    io.println(&format!(
        "  Source URL:        {}",
        entry.provenance.source_url
    ))?;
    io.println(&format!(
        "  Dataset:           {}",
        entry.provenance.dataset
    ))?;
    io.println(&format!(
        "  Weights License:   {} (commercial_use = {})",
        entry.license, entry.commercial_use
    ))?;
    let required_features = if entry.tokenizer_backend.required_features.is_empty() {
        String::from("(none)")
    } else {
        entry.tokenizer_backend.required_features.join(", ")
    };
    io.println(&format!("  Required Features: {required_features}"))?;

    if !entry.commercial_use {
        io.println(&format!(
            "  WARNING: Non-commercial restriction — '{}' is licensed under '{}' and MUST NOT be used for commercial purposes.",
            entry.id, entry.license
        ))?;
    }
    Ok(())
}

fn format_archive_size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    if bytes >= MIB {
        format!("{:.1} MiB", (bytes as f64) / (MIB as f64))
    } else if bytes >= KIB {
        format!("{:.1} KiB", (bytes as f64) / (KIB as f64))
    } else {
        format!("{bytes} B")
    }
}

fn fetch_direct_archive(
    args: &DownloadArgs,
    target: &str,
    transport: &dyn HttpTransport,
    io: &CliIo,
) -> Result<(Vec<u8>, bool, Option<String>)> {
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

/// RAII cleanup guard ensuring temporary archive files are removed on error unwind.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn cleanup_now(&mut self) {
        if self.path.exists() && fs::remove_file(&self.path).is_err() {
            // Best-effort cleanup before returning an explicit error.
        }
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed && self.path.exists() && fs::remove_file(&self.path).is_err() {
            // Best-effort cleanup during error unwind; primary error is already propagating.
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
    stage_extract_validate_and_commit(install_root, hint_name, |staging_dir| {
        if is_zip {
            extract_zip_secure_with_limits(archive_bytes, staging_dir, limits)
        } else {
            extract_targz_secure_with_limits(archive_bytes, staging_dir, limits)
        }
    })
}

fn stage_validate_and_install_from_file(
    archive_file: &Path,
    is_zip: bool,
    install_root: &Path,
    hint_name: Option<&str>,
    limits: ArchiveExtractLimits,
) -> Result<String> {
    stage_extract_validate_and_commit(install_root, hint_name, |staging_dir| {
        let file = File::open(archive_file)?;
        if is_zip {
            extract_zip_reader_secure_with_limits(file, staging_dir, limits)
        } else {
            extract_targz_reader_secure_with_limits(file, staging_dir, limits)
        }
    })
}

fn stage_extract_validate_and_commit<F>(
    install_root: &Path,
    hint_name: Option<&str>,
    extract_fn: F,
) -> Result<String>
where
    F: FnOnce(&Path) -> Result<()>,
{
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

    extract_fn(staging_guard.path())?;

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

    #[test]
    fn community_flag_combinations_and_offline_bundled_list_work() {
        assert_eq!(
            DEFAULT_COMMUNITY_REGISTRY_URL,
            "https://raw.githubusercontent.com/luxiant/spacy/main/community-models/registry.json"
        );

        let (io, captured) = CliIo::captured();
        run_download(
            &DownloadArgs {
                community: true,
                list: true,
                offline: true,
                ..DownloadArgs::default()
            },
            &io,
        )
        .unwrap();
        let out = captured.stdout();
        assert!(out.contains("ID"));
        assert!(out.contains("COMMERCIAL"));

        // --list without --community rejected
        let err = run_download(
            &DownloadArgs {
                model: Some(String::from("en_core_web_sm")),
                list: true,
                ..DownloadArgs::default()
            },
            &io,
        )
        .unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        // --community <MODEL> with --offline rejected
        let err2 = run_download(
            &DownloadArgs {
                model: Some(String::from("hu_core_news_md")),
                community: true,
                offline: true,
                ..DownloadArgs::default()
            },
            &io,
        )
        .unwrap_err();
        assert!(matches!(err2, SpacyError::InvalidInput(_)));
    }
}
