//! `spacy info` subcommand (`DQ-221`, `DQ-226`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use spacy::error::{Result, SpacyError};
use spacy::serde::read_json;
use spacy::util::default_models_dir;

use crate::cli_io::CliIo;
use crate::commands::download::{DEFAULT_SPACY_COMPAT_VERSION, resolve_model_url_info};
use crate::common::string_to_list;

// DD:DQ-221 — Provide spacy info for runtime installation metadata, installed models, model meta.json, and --url lookup.
// DD:DQ-226 — Discover locally installed models in SPACY_MODEL_DIR and default_models_dir().

/// Arguments for `spacy info`.
#[derive(Debug, Clone)]
pub struct InfoArgs {
    /// Optional model name or local directory path.
    pub model: Option<String>,
    /// Format output as GitHub-flavored Markdown (`--markdown` / `-md`).
    pub markdown: bool,
    /// Suppress output (`--silent` / `-s`).
    pub silent: bool,
    /// Comma-separated keys to exclude (default `"labels"`).
    pub exclude: String,
    /// Print the compatible download URL for `model` (`--url` / `-u`).
    pub url: bool,
    /// Optional override for `compatibility.json` URL (testing/mirrors).
    pub compatibility_url: Option<String>,
    /// Optional override for release download base URL (testing/mirrors).
    pub download_url: Option<String>,
    /// Optional spaCy minor compatibility version (default `"3.8"`).
    pub spacy_version: Option<String>,
}

/// Execute `spacy info`.
pub fn run_info(args: &InfoArgs, io: &CliIo) -> Result<()> {
    let exclude_keys: BTreeSet<String> = string_to_list(&args.exclude).into_iter().collect();

    if args.url {
        let Some(model) = args.model.as_deref() else {
            return Err(SpacyError::InvalidInput(String::from(
                "--url option requires a pipeline name.",
            )));
        };
        let url_info = resolve_model_url_info(
            model,
            args.spacy_version
                .as_deref()
                .unwrap_or(DEFAULT_SPACY_COMPAT_VERSION),
            args.compatibility_url.as_deref(),
            args.download_url.as_deref(),
            false,
        )?;
        if !args.silent {
            io.println(&url_info.download_url)?;
        }
        return Ok(());
    }

    let (title, rows) = if let Some(model) = args.model.as_deref() {
        let model_dir = locate_model_dir_for_info(model)?;
        let meta_path = model_dir.join("meta.json");
        if !meta_path.is_file() {
            return Err(SpacyError::InvalidInput(format!(
                "Can't find pipeline meta.json at '{}'",
                meta_path.display()
            )));
        }
        let meta: spacy::LanguageMeta = read_json(&meta_path)?;
        let mut map: BTreeMap<String, String> = BTreeMap::new();
        map.insert(String::from("lang"), meta.lang);
        map.insert(String::from("name"), meta.name);
        map.insert(String::from("version"), meta.version);
        map.insert(String::from("spacy_version"), meta.spacy_version);
        map.insert(String::from("description"), meta.description);
        map.insert(String::from("author"), meta.author);
        map.insert(String::from("email"), meta.email);
        map.insert(String::from("url"), meta.url);
        map.insert(String::from("license"), meta.license);
        map.insert(String::from("pipeline"), meta.pipeline.join(", "));
        map.insert(String::from("components"), meta.components.join(", "));
        map.insert(String::from("disabled"), meta.disabled.join(", "));
        map.insert(
            String::from("vectors"),
            format!(
                "{} keys, {} vectors ({} dimensions)",
                meta.vectors.keys, meta.vectors.vectors, meta.vectors.width
            ),
        );
        if !meta.labels.is_empty() {
            let label_summary: Vec<String> = meta
                .labels
                .iter()
                .map(|(k, v)| format!("{k} ({})", v.len()))
                .collect();
            map.insert(String::from("labels"), label_summary.join(", "));
        }
        let canonical = fs::canonicalize(&model_dir).unwrap_or(model_dir);
        map.insert(String::from("source"), canonical.display().to_string());
        (format!("Info about pipeline '{model}'"), map)
    } else {
        let installed = discover_installed_models();
        let pipelines_str = if installed.is_empty() {
            String::from("(none)")
        } else {
            installed
                .iter()
                .map(|(name, ver)| format!("{name} ({ver})"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let models_dir_str = default_models_dir().map_or_else(
            || String::from("(unavailable)"),
            |p| p.display().to_string(),
        );
        let mut map: BTreeMap<String, String> = BTreeMap::new();
        map.insert(
            String::from("spaCy Rust version"),
            String::from(env!("CARGO_PKG_VERSION")),
        );
        map.insert(
            String::from("Compatible spaCy wire"),
            String::from(DEFAULT_SPACY_COMPAT_VERSION),
        );
        map.insert(
            String::from("Platform"),
            format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        );
        map.insert(String::from("Models directory"), models_dir_str);
        map.insert(String::from("Pipelines"), pipelines_str);
        (String::from("Info about spaCy"), map)
    };

    if args.silent {
        return Ok(());
    }

    if args.markdown {
        io.println(&format!("## {title}\n"))?;
        for (k, v) in &rows {
            if exclude_keys.contains(k) {
                continue;
            }
            if k == "source" {
                continue;
            }
            io.println(&format!("- **{k}:** {v}"))?;
        }
    } else {
        io.println(&format!("=== {title} ==="))?;
        for (k, v) in &rows {
            if exclude_keys.contains(k) {
                continue;
            }
            io.println(&format!("{k:<24} {v}"))?;
        }
    }
    Ok(())
}

fn locate_model_dir_for_info(name_or_path: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(name_or_path);
    if direct.exists() {
        return resolve_meta_dir(&direct);
    }
    if let Some(env_paths) = std::env::var_os("SPACY_MODEL_PATH") {
        for base in std::env::split_paths(&env_paths) {
            let cand = base.join(name_or_path);
            if cand.exists() {
                return resolve_meta_dir(&cand);
            }
        }
    }
    if let Some(env_dir) = std::env::var_os("SPACY_MODEL_DIR") {
        let base = PathBuf::from(env_dir);
        let cand = base.join(name_or_path);
        if cand.exists() {
            return resolve_meta_dir(&cand);
        }
        if base.exists()
            && base
                .file_name()
                .is_some_and(|bn| bn == std::ffi::OsStr::new(name_or_path))
        {
            return resolve_meta_dir(&base);
        }
    }
    if let Some(def_dir) = default_models_dir() {
        let cand = def_dir.join(name_or_path);
        if cand.exists() {
            return resolve_meta_dir(&cand);
        }
    }
    Err(SpacyError::domain(
        "E050",
        format!("Can't find model '{name_or_path}'."),
    ))
}

fn resolve_meta_dir(dir: &Path) -> Result<PathBuf> {
    if dir.join("meta.json").is_file() {
        return Ok(dir.to_path_buf());
    }
    if dir.is_dir() {
        let mut children: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let p = entry?.path();
            if p.is_dir() && p.join("meta.json").is_file() {
                children.push(p);
            }
        }
        children.sort();
        if let Some(first) = children.into_iter().next() {
            return Ok(first);
        }
    }
    Err(SpacyError::InvalidInput(format!(
        "Can't find pipeline meta.json in '{}'",
        dir.display()
    )))
}

fn discover_installed_models() -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(env_dir) = std::env::var_os("SPACY_MODEL_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            roots.push(p);
        }
    }
    if let Some(def) = default_models_dir()
        && def.is_dir()
    {
        roots.push(def);
    }
    for root in roots {
        let Ok(entries) = fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() {
                continue;
            }
            if let Ok(meta_dir) = resolve_meta_dir(&p)
                && let Ok(meta) = read_json::<spacy::LanguageMeta>(meta_dir.join("meta.json"))
            {
                let full_name = if meta.name.starts_with(&format!("{}_", meta.lang)) {
                    meta.name
                } else {
                    format!("{}_{}", meta.lang, meta.name)
                };
                found.insert(full_name, meta.version);
            }
        }
    }
    found
}
