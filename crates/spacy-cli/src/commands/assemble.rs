//! `spacy assemble` subcommand delegating 1:1 to `init_nlp_with_options` and `nlp.to_disk`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spacy::config::ConfigValue;
use spacy::error::Result;
use spacy::training::{InitNlpOptions, init_nlp_with_options};

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
};

// DD:DQ-222 — Delegate assemble 1:1 to init_nlp_with_options and Language::to_disk with --code rejection.
// DD:DQ-223 — Assemble and serialize a pipeline directory directly from config.cfg.

/// Arguments for `spacy assemble`.
#[derive(Debug, Clone)]
pub struct AssembleArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Output directory to store the assembled pipeline.
    pub output_path: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Verbose logging (`-V`).
    pub verbose: bool,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy assemble`.
pub fn run_assemble(args: &AssembleArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;

    io.println("======================== Initializing pipeline ========================")?;
    let nlp = init_nlp_with_options(
        &raw_cfg,
        InitNlpOptions {
            language_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..InitNlpOptions::default()
        },
    )?;
    io.println("Initialized pipeline.")?;

    io.println("========================= Serializing to disk =========================")?;
    if !args.output_path.exists() {
        fs::create_dir_all(&args.output_path)?;
    }
    nlp.to_disk(&args.output_path, &[])?;
    io.println(&format!(
        "Saved assembled pipeline to '{}'.",
        args.output_path.display()
    ))?;
    Ok(())
}
