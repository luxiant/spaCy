//! `spacy package` subcommand validating model metadata, assembling the standard nested
//! package directory, and creating deterministic `.tar.gz` sdists.

use std::fs;
use std::path::{Path, PathBuf};

use spacy::LanguageMeta;
use spacy::error::{Result, SpacyError};
use spacy::serde::{json_dumps, read_json};

use crate::cli_io::CliIo;
use crate::commands::archive::create_deterministic_targz;
use crate::common::{cli_load_from_disk, reject_code_paths, string_to_list};

// DD:DQ-225 — Validate config.cfg/meta.json (lang, name, version, PEP 426), assemble nested layout, build deterministic dist/.tar.gz, and reject wheel.

const DOC_FILENAMES: &[&str] = &["LICENSE", "LICENSES_SOURCES", "README.md"];

/// Arguments for `spacy package`.
#[derive(Debug, Clone)]
pub struct PackageArgs {
    /// Directory containing trained pipeline (`config.cfg` + `meta.json`).
    pub input_dir: PathBuf,
    /// Output parent directory.
    pub output_dir: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_paths: String,
    /// Optional explicit `meta.json` override path (`-m`).
    pub meta_path: Option<PathBuf>,
    /// Optional package name override (`-n`).
    pub name: Option<String>,
    /// Optional package version override (`-v`).
    pub version: Option<String>,
    /// Build format(s): `"sdist"` or `"none"` (`"wheel"` rejected with `InvalidInput`).
    pub build: String,
    /// Overwrite existing target directory (`-f` / `-F`).
    pub force: bool,
}

/// Execute `spacy package`.
pub fn run_package(args: &PackageArgs, io: &CliIo) -> Result<()> {
    reject_code_paths(Some(&args.code_paths))?;

    let formats = string_to_list(&args.build);
    let mut create_sdist = false;
    for fmt in &formats {
        match fmt.as_str() {
            "sdist" => create_sdist = true,
            "none" => {
                create_sdist = false;
            }
            "wheel" => {
                return Err(SpacyError::InvalidInput(String::from(
                    "Building Python wheels (--build wheel) requires Python setuptools/build and is not supported in pure Rust spacy CLI. Use --build sdist or --build none.",
                )));
            }
            other => {
                return Err(SpacyError::InvalidInput(format!(
                    "Unknown --build format '{other}'. Supported: sdist, none."
                )));
            }
        }
    }

    if !args.input_dir.is_dir() {
        return Err(SpacyError::InvalidInput(format!(
            "Pipeline input directory not found: '{}'",
            args.input_dir.display()
        )));
    }
    if !args.output_dir.is_dir() {
        return Err(SpacyError::InvalidInput(format!(
            "Output directory not found: '{}'",
            args.output_dir.display()
        )));
    }
    let cfg_path = args.input_dir.join("config.cfg");
    if !cfg_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!(
                "Could not read config.cfg from '{}'.",
                args.input_dir.display()
            ),
        ));
    }

    let meta_path = match &args.meta_path {
        Some(p) => p.clone(),
        None => args.input_dir.join("meta.json"),
    };
    if !meta_path.is_file() {
        return Err(SpacyError::InvalidInput(format!(
            "Can't load pipeline meta.json from '{}'",
            meta_path.display()
        )));
    }

    // Validate model loadability and read meta.json.
    let nlp = cli_load_from_disk(&args.input_dir)?;
    let mut meta: LanguageMeta = read_json(&meta_path)?;
    if let Some(name_override) = &args.name {
        meta.name = name_override.clone();
    }
    if let Some(ver_override) = &args.version {
        meta.version = ver_override.clone();
    }
    validate_package_meta(&meta)?;

    // Synchronize pipeline/components/vectors metadata from loaded pipeline.
    if meta.pipeline.is_empty() {
        meta.pipeline = nlp.pipe_names().into_iter().map(String::from).collect();
    }
    if meta.components.is_empty() {
        meta.components = nlp
            .component_names()
            .into_iter()
            .map(String::from)
            .collect();
    }

    let model_name = if meta.name.starts_with(&format!("{}_", meta.lang)) {
        meta.name.clone()
    } else {
        format!("{}_{}", meta.lang, meta.name)
    };
    let model_name_v = format!("{model_name}-{}", meta.version);

    let main_path = args.output_dir.join(&model_name_v);
    let package_path = main_path.join(&model_name);
    let nested_data_path = package_path.join(&model_name_v);

    if main_path.exists() {
        if args.force {
            fs::remove_dir_all(&main_path)?;
        } else {
            return Err(SpacyError::InvalidInput(format!(
                "Package directory '{}' already exists. Delete it or pass --force / -F to overwrite.",
                main_path.display()
            )));
        }
    }

    fs::create_dir_all(&package_path)?;
    copy_dir_recursive(&args.input_dir, &nested_data_path)?;

    // Copy optional documentation files (LICENSE, LICENSES_SOURCES, README.md) to top level.
    for doc_name in DOC_FILENAMES {
        let src = nested_data_path.join(doc_name);
        if src.is_file() {
            fs::copy(&src, main_path.join(doc_name))?;
        }
    }

    // Generate README.md if absent.
    let readme_path = main_path.join("README.md");
    if !readme_path.is_file() {
        let readme = generate_readme(&meta, &model_name);
        fs::write(&readme_path, &readme)?;
        fs::write(nested_data_path.join("README.md"), &readme)?;
    }

    // Write validated meta.json to main_path, package_path (for spacy::load resolution), and nested_data_path.
    let meta_json = json_dumps(&meta)?;
    fs::write(main_path.join("meta.json"), &meta_json)?;
    fs::write(package_path.join("meta.json"), &meta_json)?;
    fs::write(nested_data_path.join("meta.json"), &meta_json)?;

    io.println(&format!(
        "Successfully created package directory '{}' at '{}'.",
        model_name_v,
        main_path.display()
    ))?;

    if create_sdist {
        let dist_dir = main_path.join("dist");
        fs::create_dir_all(&dist_dir)?;
        let archive_path = dist_dir.join(format!("{model_name_v}.tar.gz"));
        // Package the contents of main_path (excluding dist/ itself) deterministically.
        let stage_dir = args.output_dir.join(format!(
            ".spacy_pkg_stage_{}_{}",
            model_name_v,
            std::process::id()
        ));
        if stage_dir.exists() {
            fs::remove_dir_all(&stage_dir)?;
        }
        copy_dir_excluding(&main_path, &stage_dir, Some("dist"))?;
        let build_res = create_deterministic_targz(&stage_dir, &model_name_v, &archive_path);
        let cleanup_res = fs::remove_dir_all(&stage_dir);
        build_res?;
        cleanup_res?;
        io.println(&format!(
            "Successfully created deterministic sdist archive '{}'.",
            archive_path.display()
        ))?;
    }

    Ok(())
}

/// Validate required `meta.json` keys (`lang`, `name`, `version`) and PEP 426 package name rules.
pub(crate) fn validate_package_meta(meta: &LanguageMeta) -> Result<()> {
    if meta.lang.trim().is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Invalid meta.json: required field 'lang' is empty.",
        )));
    }
    if meta.name.trim().is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Invalid meta.json: required field 'name' is empty.",
        )));
    }
    if meta.version.trim().is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Invalid meta.json: required field 'version' is empty.",
        )));
    }
    if !is_permitted_pep426_name(&meta.name) {
        return Err(SpacyError::InvalidInput(format!(
            "Model name ('{}') is not a permitted PEP 426 package name (expected ASCII letters, digits, '.', '_', or '-').",
            meta.name
        )));
    }
    Ok(())
}

/// Check PEP 426 permitted name pattern `^([A-Z0-9]|[A-Z0-9][A-Z0-9._-]*[A-Z0-9])$` (case-insensitive).
#[must_use]
pub(crate) fn is_permitted_pep426_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() || !bytes[bytes.len() - 1].is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

fn generate_readme(meta: &LanguageMeta, model_name: &str) -> String {
    let pipeline = meta
        .pipeline
        .iter()
        .map(|p| format!("`{p}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let components = meta
        .components
        .iter()
        .map(|c| format!("`{c}`"))
        .collect::<Vec<_>>()
        .join(", ");
    let vectors = format!(
        "{} keys, {} unique vectors ({} dimensions)",
        meta.vectors.keys, meta.vectors.vectors, meta.vectors.width
    );
    let author = if meta.author.is_empty() {
        "n/a"
    } else {
        meta.author.as_str()
    };
    let license = if meta.license.is_empty() {
        "n/a"
    } else {
        meta.license.as_str()
    };

    let mut md = String::new();
    if !meta.description.is_empty() {
        md.push_str(&meta.description);
        md.push_str("\n\n");
    }
    md.push_str("| Feature | Description |\n| --- | --- |\n");
    md.push_str(&format!("| **Name** | `{model_name}` |\n"));
    md.push_str(&format!("| **Version** | `{}` |\n", meta.version));
    md.push_str(&format!("| **spaCy** | `{}` |\n", meta.spacy_version));
    md.push_str(&format!("| **Default Pipeline** | {pipeline} |\n"));
    md.push_str(&format!("| **Components** | {components} |\n"));
    md.push_str(&format!("| **Vectors** | {vectors} |\n"));
    md.push_str(&format!("| **License** | `{license}` |\n"));
    md.push_str(&format!("| **Author** | {author} |\n"));

    if !meta.labels.is_empty() {
        md.push_str("\n### Label Scheme\n\n| Component | Labels |\n| --- | --- |\n");
        for (pipe, labels) in &meta.labels {
            if labels.is_empty() {
                continue;
            }
            let joined = labels
                .iter()
                .map(|l| format!("`{}`", l.replace('|', "\\|")))
                .collect::<Vec<_>>()
                .join(", ");
            md.push_str(&format!("| **`{pipe}`** | {joined} |\n"));
        }
    }
    md
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    copy_dir_excluding(src, dst, None)
}

fn copy_dir_excluding(src: &Path, dst: &Path, exclude_top_dir: Option<&str>) -> Result<()> {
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
        if let Some(ex) = exclude_top_dir
            && name == std::ffi::OsStr::new(ex)
        {
            continue;
        }
        let target = dst.join(name);
        if path.is_dir() {
            copy_dir_excluding(&path, &target, None)?;
        } else if path.is_file() {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}
