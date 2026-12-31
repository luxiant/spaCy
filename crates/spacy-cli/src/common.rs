//! Shared CLI utilities: config overrides, `--gpu-id` backend selection, `--code` rejection,
//! exit codes, and deterministic directory traversal.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy::Ops;
use spacy::config::{Config, ConfigValue};
use spacy::error::{Result, SpacyError};
use spacy::lang::LanguageRegistry;
use spacy::registry::RegistryHub;
use spacy::{Language, LoadOptions};

// DD:DQ-220 — Enforce strict dot-path override parsing, non-fallback --gpu-id resolution, and 0/1/2 exit codes.
// DD:DQ-222 — Reject dynamic Python --code/-c loading explicitly with SpacyError::InvalidInput.
// DD:DQ-378 — Inject community_language_registry and community_registry_hub into CLI execution commands when community-segmenters is enabled.

/// Process exit code on success.
pub const EXIT_SUCCESS: u8 = 0;
/// Process exit code on execution or validation error (`SpacyError`).
pub const EXIT_ERROR: u8 = 1;
/// Process exit code on CLI argument syntax error.
pub const EXIT_USAGE: u8 = 2;

/// Reject Python dynamic `--code` / `-c` loading explicitly rather than silently ignoring it.
pub fn reject_code_arg(code_path: Option<&Path>) -> Result<()> {
    if let Some(path) = code_path {
        return Err(SpacyError::InvalidInput(format!(
            "Dynamic Python code loading via --code ('{}') is not supported in the static Rust spacy CLI.",
            path.display()
        )));
    }
    Ok(())
}

/// Reject comma-separated Python `--code` paths when non-empty.
pub fn reject_code_paths(code_paths: Option<&str>) -> Result<()> {
    if let Some(raw) = code_paths
        && !raw.trim().is_empty()
    {
        return Err(SpacyError::InvalidInput(format!(
            "Dynamic Python code loading via --code ('{raw}') is not supported in the static Rust spacy CLI."
        )));
    }
    Ok(())
}

/// Resolve an [`Ops`] backend from `--gpu-id` / `-g`.
///
/// - `-1`: CPU (`spacy::require_cpu()`)
/// - `>= 0`: explicit accelerator (`spacy::require_gpu(id as usize)?`, no silent CPU fallback)
/// - `< -1`: rejected with `SpacyError::InvalidInput`
pub fn resolve_ops_from_gpu_id(gpu_id: i32) -> Result<Arc<dyn Ops>> {
    if gpu_id == -1 {
        Ok(spacy::require_cpu())
    } else if gpu_id >= 0 {
        spacy::require_gpu(gpu_id as usize)
    } else {
        Err(SpacyError::InvalidInput(format!(
            "Invalid --gpu-id value {gpu_id}: expected -1 for CPU or a non-negative GPU index."
        )))
    }
}

/// Parse trailing CLI config overrides (`--<section>.<key> <value>` and
/// `--<section>.<key>=<value>`) into a deterministic `BTreeMap<String, ConfigValue>`.
///
/// Rejects flags without a dot (`.`), positional tokens not starting with `--`, empty keys,
/// or options missing a value with `SpacyError::InvalidInput`.
pub fn parse_config_overrides(args: &[String]) -> Result<BTreeMap<String, ConfigValue>> {
    let mut result = BTreeMap::new();
    let mut i = 0usize;

    while i < args.len() {
        let token = &args[i];
        let Some(stripped) = token.strip_prefix("--") else {
            return Err(SpacyError::InvalidInput(format!(
                "Invalid config override '{token}': expected '--<section>.<key> <value>'."
            )));
        };

        let (raw_key, raw_value) = if let Some((k, v)) = stripped.split_once('=') {
            i += 1;
            (k, v.to_string())
        } else {
            if i + 1 >= args.len() {
                return Err(SpacyError::InvalidInput(format!(
                    "Missing value for config override '{token}'."
                )));
            }
            let next = &args[i + 1];
            if next.starts_with("--") {
                return Err(SpacyError::InvalidInput(format!(
                    "Missing value for config override '{token}' (followed by '{next}')."
                )));
            }
            i += 2;
            (stripped, next.clone())
        };

        if !raw_key.contains('.') {
            return Err(SpacyError::InvalidInput(format!(
                "Unknown CLI option '--{raw_key}': config overrides must use dot notation '--<section>.<key>'."
            )));
        }
        let normalized_key = raw_key.replace('-', "_");
        if normalized_key.split('.').any(str::is_empty) {
            return Err(SpacyError::InvalidInput(format!(
                "Invalid config override key '--{raw_key}': empty section or key segment."
            )));
        }

        let value = parse_override_value(&raw_value);
        result.insert(normalized_key, value);
    }

    Ok(result)
}

/// Parse a single CLI override value string into a [`ConfigValue`] using spaCy `.cfg` literal rules.
#[must_use]
pub fn parse_override_value(raw: &str) -> ConfigValue {
    let trimmed = raw.trim();
    match trimmed {
        "null" | "None" => return ConfigValue::Null,
        "true" | "True" => return ConfigValue::Bool(true),
        "false" | "False" => return ConfigValue::Bool(false),
        _ => {}
    }
    if let Ok(int_val) = trimmed.parse::<i64>() {
        return ConfigValue::Int(int_val);
    }
    if let Ok(float_val) = trimmed.parse::<f64>()
        && float_val.is_finite()
    {
        return ConfigValue::Float(float_val);
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
    {
        let snippet = format!("[_]\nv = {trimmed}\n");
        if let Ok(cfg) = Config::from_str(&snippet)
            && let Ok(val) = cfg.get_value("_.v")
        {
            return val.clone();
        }
    }
    ConfigValue::String(raw.to_string())
}

/// Split a comma-separated CLI string (optionally bracketed or quoted) into trimmed items.
#[must_use]
pub fn string_to_list(raw: &str) -> Vec<String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return Vec::new();
    }
    if s.starts_with('[') && s.ends_with(']') && s.len() >= 2 {
        s = &s[1..s.len() - 1];
    }
    let mut out = Vec::new();
    for part in s.split(',') {
        let mut p = part.trim();
        if ((p.starts_with('\'') && p.ends_with('\'')) || (p.starts_with('"') && p.ends_with('"')))
            && p.len() >= 2
        {
            p = &p[1..p.len() - 1];
        }
        let p = p.trim();
        if !p.is_empty() {
            out.push(p.to_string());
        }
    }
    out
}

/// Recursively collect non-hidden files under `path` in deterministic lexicographical order,
/// optionally filtering by extension suffix (e.g. `Some("conllu")` or `None`).
pub fn walk_directory(path: &Path, suffix: Option<&str>) -> Result<Vec<PathBuf>> {
    if !path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Path does not exist: '{}'",
            path.display()
        )));
    }
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    collect_files_sorted(path, suffix, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_files_sorted(dir: &Path, suffix: Option<&str>, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?.path());
    }
    entries.sort();
    for entry_path in entries {
        let Some(name) = entry_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if entry_path.is_dir() {
            collect_files_sorted(&entry_path, suffix, out)?;
        } else if entry_path.is_file() {
            let matches = match suffix {
                None => true,
                Some(ext) => {
                    let dot_ext = if ext.starts_with('.') {
                        ext.to_string()
                    } else {
                        format!(".{ext}")
                    };
                    name.ends_with(&dot_ext)
                }
            };
            if matches {
                out.push(entry_path);
            }
        }
    }
    Ok(())
}

/// Load a `.cfg` file from `path` (or read from stdin if `path == "-"` — returns explicit error
/// if `path` does not exist) and apply CLI overrides without prematurely interpolating.
pub fn load_config_with_overrides(
    config_path: &Path,
    overrides: &BTreeMap<String, ConfigValue>,
) -> Result<Config> {
    if !config_path.is_file() {
        return Err(SpacyError::InvalidInput(format!(
            "Config file not found: '{}'",
            config_path.display()
        )));
    }
    let mut cfg = Config::from_file(config_path)?;
    if !overrides.is_empty() {
        cfg.apply_overrides(overrides)?;
    }
    Ok(cfg)
}

/// Format a [`SpacyError`] as a concise user-facing diagnostic line for exit code `1`.
#[must_use]
pub fn format_cli_error(err: &SpacyError) -> String {
    format!("Error: {err}")
}

/// Build the CLI [`LanguageRegistry`], merging community languages when the
/// `community-segmenters` feature is active.
pub(crate) fn cli_language_registry() -> Result<LanguageRegistry> {
    #[cfg(feature = "community-segmenters")]
    {
        spacy_community_pipeline::community_language_registry()
    }
    #[cfg(not(feature = "community-segmenters"))]
    {
        spacy::builtin_language_registry()
    }
}

/// Build the CLI training [`RegistryHub`], merging community `@tokenizers` onto
/// `builtin_training_registry_hub` when `community-segmenters` is active so
/// `@optimizers`, `@schedules`, and `@scorers` remain intact.
pub(crate) fn cli_training_registry_hub() -> Result<RegistryHub> {
    #[cfg(feature = "community-segmenters")]
    {
        let mut hub = spacy::training::builtin_training_registry_hub()?;
        spacy_community_pipeline::register_community_registries(&mut hub)?;
        Ok(hub)
    }
    #[cfg(not(feature = "community-segmenters"))]
    {
        spacy::training::builtin_training_registry_hub()
    }
}

/// Load a [`Language`] pipeline for CLI inference/evaluation commands, injecting
/// community language and tokenizer registries when `community-segmenters` is active.
pub(crate) fn cli_load_model_with_ops(
    model: impl AsRef<Path>,
    ops: Option<Arc<dyn Ops>>,
) -> Result<Language> {
    #[cfg(feature = "community-segmenters")]
    {
        let lang_reg = spacy_community_pipeline::community_language_registry()?;
        let hub = spacy_community_pipeline::community_registry_hub()?;
        spacy::load_with_options(
            model,
            LoadOptions {
                ops,
                language_registry: Some(&lang_reg),
                registry_hub: Some(&hub),
                ..LoadOptions::default()
            },
        )
    }
    #[cfg(not(feature = "community-segmenters"))]
    {
        spacy::load_with_options(
            model,
            LoadOptions {
                ops,
                ..LoadOptions::default()
            },
        )
    }
}

/// Construct a blank [`Language`] pipeline for CLI conversion helpers, supporting
/// community languages when `community-segmenters` is active.
pub(crate) fn cli_blank_model(lang: &str) -> Result<Language> {
    #[cfg(feature = "community-segmenters")]
    {
        spacy_community_pipeline::blank_community(lang)
    }
    #[cfg(not(feature = "community-segmenters"))]
    {
        spacy::blank(lang)
    }
}

/// Restore a serialized [`Language`] directory from disk for `package` validation,
/// injecting community registries when `community-segmenters` is active.
pub(crate) fn cli_load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    #[cfg(feature = "community-segmenters")]
    {
        let lang_reg = spacy_community_pipeline::community_language_registry()?;
        let hub = spacy_community_pipeline::community_registry_hub()?;
        spacy::load_from_disk_with_options(
            path,
            spacy::FromConfigOptions {
                lang_registry: Some(&lang_reg),
                registry_hub: Some(&hub),
                ..spacy::FromConfigOptions::default()
            },
        )
    }
    #[cfg(not(feature = "community-segmenters"))]
    {
        spacy::load_from_disk(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_config_overrides_handles_space_equals_and_typed_literals() {
        let args: Vec<String> = vec![
            "--training.max_steps",
            "50",
            "--training.dropout=0.25",
            "--paths.train",
            "./train.spacy",
            "--training.use-averages=true",
            "--system.gpu_allocator=null",
            "--nlp.disabled=[\"parser\"]",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = parse_config_overrides(&args).unwrap();
        assert_eq!(
            parsed.get("training.max_steps"),
            Some(&ConfigValue::Int(50))
        );
        assert_eq!(
            parsed.get("training.dropout"),
            Some(&ConfigValue::Float(0.25))
        );
        assert_eq!(
            parsed.get("paths.train"),
            Some(&ConfigValue::String(String::from("./train.spacy")))
        );
        assert_eq!(
            parsed.get("training.use_averages"),
            Some(&ConfigValue::Bool(true))
        );
        assert_eq!(parsed.get("system.gpu_allocator"), Some(&ConfigValue::Null));
        assert_eq!(
            parsed.get("nlp.disabled"),
            Some(&ConfigValue::Array(vec![ConfigValue::String(
                String::from("parser")
            )]))
        );
    }

    #[test]
    fn parse_config_overrides_rejects_unknown_flags_and_missing_values() {
        let no_dot = vec![String::from("--unknown"), String::from("1")];
        assert!(parse_config_overrides(&no_dot).is_err());

        let missing_val = vec![String::from("--training.max_steps")];
        assert!(parse_config_overrides(&missing_val).is_err());

        let flag_as_val = vec![
            String::from("--training.max_steps"),
            String::from("--training.dropout"),
            String::from("0.1"),
        ];
        assert!(parse_config_overrides(&flag_as_val).is_err());

        let bare = vec![String::from("positional")];
        assert!(parse_config_overrides(&bare).is_err());
    }

    #[test]
    fn resolve_ops_from_gpu_id_selects_cpu_and_rejects_invalid_or_unavailable_gpu() {
        let cpu = resolve_ops_from_gpu_id(-1).unwrap();
        assert!(!cpu.is_accelerated());
        assert!(resolve_ops_from_gpu_id(-2).is_err());
        if !spacy::is_gpu_available() {
            assert!(resolve_ops_from_gpu_id(0).is_err());
        }
    }

    #[test]
    fn reject_code_arg_returns_invalid_input() {
        assert!(reject_code_arg(None).is_ok());
        let err = reject_code_arg(Some(Path::new("custom.py"))).unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        assert!(!format_cli_error(&err).contains("DD:"));
    }

    #[cfg(feature = "community-segmenters")]
    #[test]
    fn community_segmenters_cli_helpers_preserve_training_hub_and_enable_13_languages() {
        let lang_reg = cli_language_registry().unwrap();
        for iso in spacy_community_pipeline::COMMUNITY_TARGET_LANGUAGES {
            assert!(lang_reg.contains(iso), "missing language {iso}");
        }
        assert!(lang_reg.contains("en"));
        assert!(lang_reg.contains("xx"));

        let hub = cli_training_registry_hub().unwrap();
        assert!(hub.contains(
            "tokenizers",
            spacy_community_pipeline::SEGMENTER_TOKENIZER_FACTORY_NAME
        ));
        assert!(hub.contains("optimizers", "Adam.v1"));
        assert!(hub.contains("schedules", "compounding.v1"));
        assert!(hub.contains("scorers", "spacy.ner_scorer.v1"));

        let blank_hu = cli_blank_model("hu").unwrap();
        let doc = blank_hu.call("Budapest szép város.").unwrap();
        assert_eq!(doc.text(), "Budapest szép város.");
    }
}
