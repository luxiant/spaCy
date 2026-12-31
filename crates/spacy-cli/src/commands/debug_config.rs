//! `spacy debug config` subcommand.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use spacy::config::{Config, ConfigSection, ConfigValue};
use spacy::error::{Result, SpacyError};
use spacy::registry::RegistryHub;

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
};

// DD:DQ-221 — Validate config interpolation, pipeline assembly, [initialize], [training], and corpora references.

/// Arguments for `spacy debug config`.
#[derive(Debug, Clone)]
pub struct DebugConfigArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Show all registered `@` functions referenced in the config.
    pub show_functions: bool,
    /// Show all `${...}` interpolated variables and their resolved values.
    pub show_variables: bool,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy debug config`.
pub fn run_debug_config(args: &DebugConfigArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let interpolated = raw_cfg.interpolate()?;
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;

    io.println("=========================== Config validation ===========================")?;
    let nlp = spacy::from_config_with_options(
        &interpolated,
        spacy::FromConfigOptions {
            lang_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..spacy::FromConfigOptions::default()
        },
    )?;

    io.println("=================== Config validation for [initialize] ==================")?;
    let _init_sec = interpolated.get_section("initialize").map_err(|_| {
        SpacyError::Config(String::from(
            "Missing required [initialize] section in config.",
        ))
    })?;

    io.println("==================== Config validation for [training] ===================")?;
    let train_sec = interpolated.get_section("training").map_err(|_| {
        SpacyError::Config(String::from(
            "Missing required [training] section in config.",
        ))
    })?;

    for key in ["train_corpus", "dev_corpus"] {
        match train_sec.get(key) {
            Some(ConfigValue::String(dot_path)) if !dot_path.is_empty() => {
                let _sec = interpolated.get_section(dot_path).map_err(|_| {
                    SpacyError::Config(format!(
                        "[training] {key} references missing section '[{dot_path}]'."
                    ))
                })?;
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "[training] {key} must be a non-empty dot-notation string, got {other:?}."
                )));
            }
        }
    }

    // Validate all @registry references in [training], [corpora], [initialize], and [pretraining].
    let mut funcs = Vec::new();
    collect_registered_funcs(interpolated.root(), &mut Vec::new(), &mut funcs);
    for (path, reg_name, func_name) in &funcs {
        if matches!(
            reg_name.as_str(),
            "architectures"
                | "layers"
                | "misc"
                | "augmenters"
                | "batchers"
                | "callbacks"
                | "loggers"
                | "optimizers"
                | "readers"
                | "schedules"
                | "scorers"
        ) && !registry_contains(&hub, reg_name, func_name)
        {
            return Err(SpacyError::Registry(format!(
                "Unregistered @{reg_name} function '{func_name}' referenced at [{path}]."
            )));
        }
    }

    io.println(&format!(
        "Config is valid (lang='{}', pipeline=[{}]).",
        nlp.lang(),
        nlp.pipe_names().join(", ")
    ))?;

    if args.show_variables {
        let vars = collect_variables(&raw_cfg, &interpolated)?;
        io.println(&format!("=== Variables ({}) ===", vars.len()))?;
        for (var_expr, resolved_val) in vars {
            io.println(&format!("  {var_expr} = {resolved_val}"))?;
        }
    }

    if args.show_functions {
        io.println(&format!("=== Registered functions ({}) ===", funcs.len()))?;
        for (path, reg_name, func_name) in &funcs {
            io.println(&format!("  [{path}] @{reg_name} = \"{func_name}\""))?;
        }
    }

    Ok(())
}

fn registry_contains(hub: &RegistryHub, namespace: &str, name: &str) -> bool {
    hub.contains(namespace, name)
}

fn collect_registered_funcs(
    section: &ConfigSection,
    prefix: &mut Vec<String>,
    out: &mut Vec<(String, String, String)>,
) {
    for (key, value) in section.entries() {
        match value {
            ConfigValue::String(name) if key.starts_with('@') => {
                let reg_name = key.trim_start_matches('@').to_string();
                out.push((prefix.join("."), reg_name, name.clone()));
            }
            ConfigValue::Section(sub) => {
                prefix.push(key.clone());
                collect_registered_funcs(sub, prefix, out);
                prefix.pop();
            }
            _ => {}
        }
    }
}

fn collect_variables(raw: &Config, interpolated: &Config) -> Result<BTreeMap<String, String>> {
    let raw_str = raw.to_str()?;
    let mut vars = BTreeSet::new();
    let bytes = raw_str.as_bytes();
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'$'
            && bytes[i + 1] == b'{'
            && let Some(rel_end) = raw_str[i + 2..].find('}')
        {
            let expr = &raw_str[i..=(i + 2 + rel_end)];
            vars.insert(expr.to_string());
            i += 3 + rel_end;
            continue;
        }
        i += 1;
    }

    let mut out = BTreeMap::new();
    for var in vars {
        let inner = &var[2..var.len() - 1];
        let dot_path = inner.replace(':', ".");
        let resolved = match interpolated.get_value(&dot_path) {
            Ok(v) => format!("{v:?}"),
            Err(_) => String::from("<unresolved>"),
        };
        out.insert(var, resolved);
    }
    Ok(out)
}
