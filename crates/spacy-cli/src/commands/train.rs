//! `spacy train` subcommand delegating 1:1 to `init_nlp_with_options` and `train_with_options`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spacy::config::ConfigValue;
use spacy::error::Result;
use spacy::training::{
    ConsoleLogger, ConsoleLoggerOptions, InitNlpOptions, TrainOptions, init_nlp_with_options,
    train_with_options,
};

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
    resolve_ops_from_gpu_id,
};

// DD:DQ-222 — Delegate train 1:1 to init_nlp_with_options and train_with_options with ConsoleLogger::with_writer bound to CliIo.
// DD:DQ-223 — Support optional --output checkpoint directory, --gpu-id, config overrides, and --code rejection.

/// Arguments for `spacy train`.
#[derive(Debug, Clone)]
pub struct TrainArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Optional output directory for `model-best` and `model-last` (`-o`).
    pub output_path: Option<PathBuf>,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Verbose logging (`-V`).
    pub verbose: bool,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy train`.
pub fn run_train(args: &TrainArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;

    if let Some(out_dir) = &args.output_path {
        if !out_dir.exists() {
            fs::create_dir_all(out_dir)?;
            io.println(&format!(
                "Created output directory: '{}'",
                out_dir.display()
            ))?;
        }
        io.println(&format!(
            "Saving to output directory: '{}'",
            out_dir.display()
        ))?;
    } else {
        io.println("No output directory provided.")?;
    }

    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;

    io.println("======================== Initializing pipeline ========================")?;
    let mut nlp = init_nlp_with_options(
        &raw_cfg,
        InitNlpOptions {
            ops: Some(ops.clone()),
            language_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..InitNlpOptions::default()
        },
    )?;
    io.println("Initialized pipeline.")?;

    // Extract optional logger output_file / progress_bar settings from [training.logger]
    // while routing console table output directly through CliIo.
    let logger_opts = extract_console_logger_options(&raw_cfg)?;
    let logger = ConsoleLogger::with_writer(io.stdout_writer(), logger_opts)?;

    io.println("========================== Training pipeline ==========================")?;
    let summary = train_with_options(
        &mut nlp,
        args.output_path.as_deref(),
        TrainOptions {
            ops: Some(ops),
            registry_hub: Some(&hub),
            logger: Some(Box::new(logger)),
            ..TrainOptions::default()
        },
    )?;

    let best_str = match summary.best_score {
        Some(v) => format!("{v:.4}"),
        None => String::from("-"),
    };
    io.println(&format!(
        "Training completed (steps={}, epochs={}, best_score={best_str}).",
        summary.steps_completed, summary.epochs_completed
    ))?;
    Ok(())
}

fn extract_console_logger_options(cfg: &spacy::config::Config) -> Result<ConsoleLoggerOptions> {
    let interpolated = cfg.interpolate()?;
    let mut opts = ConsoleLoggerOptions::default();
    if let Ok(sec) = interpolated.get_section("training.logger") {
        if let Some(ConfigValue::String(pb)) = sec.get("progress_bar") {
            opts.progress_bar = Some(pb.clone());
        }
        if let Some(ConfigValue::Bool(co)) = sec.get("console_output") {
            opts.console_output = *co;
        }
        if let Some(ConfigValue::String(path)) = sec.get("output_file")
            && !path.is_empty()
        {
            opts.output_file = Some(PathBuf::from(path));
        }
    }
    Ok(opts)
}
