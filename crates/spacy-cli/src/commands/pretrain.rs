//! `spacy pretrain` subcommand delegating 1:1 to `spacy::pretrain_with_options`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spacy::config::ConfigValue;
use spacy::error::{Result, SpacyError};
use spacy::training::{PretrainOptions, parse_resume_epoch, pretrain_with_options};

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
    resolve_ops_from_gpu_id,
};

// DD:DQ-222 — Delegate pretrain 1:1 to spacy::pretrain_with_options with --code rejection and CliIo reporting.
// DD:DQ-223 — Validate [pretraining], --resume-path, --epoch-resume, and save non-interpolated config.cfg.

/// Arguments for `spacy pretrain`.
#[derive(Debug, Clone)]
pub struct PretrainArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Output directory where pretrained weights (`model{epoch}.bin`, `model-last.bin`) are saved.
    pub output_dir: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Optional path to pretrained weights to resume from (`-r`).
    pub resume_path: Option<PathBuf>,
    /// Optional explicit epoch counter to resume from (`-er`).
    pub epoch_resume: Option<usize>,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Skip writing `model-last.bin` (`-L`).
    pub skip_last: bool,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy pretrain`.
pub fn run_pretrain(args: &PretrainArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;

    if let Some(resume) = &args.resume_path {
        if resume.is_dir() {
            return Err(SpacyError::InvalidInput(format!(
                "--resume-path should be a weights file, but '{}' is a directory.",
                resume.display()
            )));
        }
        if !resume.is_file() {
            return Err(SpacyError::InvalidInput(format!(
                "--resume-path file not found: '{}'",
                resume.display()
            )));
        }
        if args.epoch_resume.is_none() {
            let _epoch = parse_resume_epoch(resume)?;
        }
    }

    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let interpolated = raw_cfg.interpolate()?;
    if interpolated.get_section("pretraining").is_err() {
        return Err(SpacyError::Config(String::from(
            "The [pretraining] block in your config is missing or empty.",
        )));
    }

    if !args.output_dir.exists() {
        fs::create_dir_all(&args.output_dir)?;
        io.println(&format!(
            "Created output directory: '{}'",
            args.output_dir.display()
        ))?;
    }
    raw_cfg.to_file(args.output_dir.join("config.cfg"))?;
    io.println("Saved config file in the output directory.")?;

    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;
    let summary = pretrain_with_options(
        &raw_cfg,
        &args.output_dir,
        PretrainOptions {
            resume_path: args.resume_path.clone(),
            epoch_resume: args.epoch_resume,
            skip_last: args.skip_last,
            ops: Some(ops),
            language_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..PretrainOptions::default()
        },
    )?;

    io.println(&format!(
        "Successfully finished pretrain (epochs={}, batches={}, final_loss={:.4}).",
        summary.epochs_completed, summary.total_batches, summary.final_loss
    ))?;
    Ok(())
}
