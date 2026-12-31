//! Command-line interface library backing the `spacy-resf` binary.
//!
//! Exposes a testable entry point ([`run_cli_from_args`]) with injectable
//! [`CliIo`] across 16 subcommands while isolating `clap`, `ureq`, `tar`, and
//! `zip` internally.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure safe Rust CPU CLI across all 16 subcommands |
//! | `cuda` | No | Forwards NVIDIA CUDA GPU acceleration to `spacy-resf/cuda` |
//! | `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf/apple-accelerate` |
//! | `community-segmenters` | No | Enables all 13 target community language segmenters and embedded lexicons via `spacy-resf-community-pipeline` |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_cli::{CliIo, EXIT_SUCCESS, run_cli_from_args};
//!
//! let (io, captured) = CliIo::captured();
//! let code = run_cli_from_args(["spacy-resf", "info", "--silent"], &io);
//! assert_eq!(code, EXIT_SUCCESS);
//! assert!(captured.stderr().is_empty());
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`cli_io`] | Injectable stdout/stderr capture (`CliIo`, `CapturedOutput`, `SharedWriter`) |
//! | [`common`] | Exit-code constants, config override parsing, and deterministic directory walking |
//! | [`commands`] | Implementations of all 16 CLI subcommands, bounded archive extraction, and HTTP helpers |

#![deny(unsafe_code)]

// DD:DQ-219 — Provide testable library entry point run_cli_from_args and CliIo with clap v4 isolated internally.
// DD:DQ-220 — Enforce unified exit codes (0 success, 1 runtime error, 2 CLI usage error) and clean stderr without DD: tags.
// DD:DQ-221 — Wire all 8 config/convert/debug/info subcommands.
// DD:DQ-222 — Wire all 6 execution/evaluation/inference/benchmark subcommands with 1:1 library delegation.
// DD:DQ-225 — Wire spacy package subcommand.
// DD:DQ-226 — Wire spacy download subcommand.
// DD:DQ-357 — Rename CLI package to spacy-resf-cli and binary command name to spacy-resf.
// DD:DQ-378 — Depend on spacy-resf-community-pipeline with default-features = false and expose optional community-segmenters feature.
// DD:DQ-379 — Extend download subcommand with --community discovery, filtering, and --offline bundled snapshot options.
// DD:DQ-388 — Promote spacy-resf-cli independently to 1.1.0 against spacy-resf-community-pipeline 1.0.0.
// DD:F-2 — Keep all external CLI/network/archive crate types strictly private.

pub mod cli_io;
pub mod commands;
pub mod common;

use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use spacy::error::Result;

pub use cli_io::{CapturedOutput, CliIo, SharedWriter};
pub use common::{
    EXIT_ERROR, EXIT_SUCCESS, EXIT_USAGE, format_cli_error, parse_config_overrides,
    parse_override_value, reject_code_arg, resolve_ops_from_gpu_id, string_to_list, walk_directory,
};

#[derive(Debug, Parser)]
#[command(
    name = "spacy-resf",
    version,
    about = "Pure Rust spaCy Command-line Interface",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: TopCommand,
}

#[derive(Debug, Subcommand)]
enum TopCommand {
    /// Commands for initializing configs and pipeline packages.
    Init {
        #[command(subcommand)]
        command: InitSubcommand,
    },
    /// Convert files into .spacy DocBin or JSON format.
    Convert {
        /// Input file or directory.
        input_path: PathBuf,
        /// Output directory or '-' for stdout (JSON only).
        #[arg(default_value = "-")]
        output_dir: PathBuf,
        /// Output file type ('spacy' or 'json').
        #[arg(long = "file-type", short = 't', default_value = "spacy")]
        file_type: String,
        /// Number of sentences per document (0 to combine all sentences).
        #[arg(long = "n-sents", short = 'n', default_value_t = 1)]
        n_sents: usize,
        /// Segment sentences automatically (for -c ner/conll).
        #[arg(long = "seg-sents", short = 's', default_value_t = false)]
        seg_sents: bool,
        /// Trained spaCy pipeline for sentence segmentation.
        #[arg(long = "model", visible_alias = "base", short = 'b')]
        model: Option<String>,
        /// Append morphology to fine-grained tags.
        #[arg(long = "morphology", short = 'm', default_value_t = false)]
        morphology: bool,
        /// Merge CoNLL-U multiword subtokens.
        #[arg(long = "merge-subtokens", short = 'T', default_value_t = false)]
        merge_subtokens: bool,
        /// Converter format ('auto', 'conllu', 'conllubio', 'conll', 'ner', 'iob', 'json', 'jsonl', 'spacy').
        #[arg(long = "converter", short = 'c', default_value = "auto")]
        converter: String,
        /// Path to JSON NER label mapping dictionary.
        #[arg(long = "ner-map")]
        ner_map: Option<PathBuf>,
        /// Language code (if tokenizer required).
        #[arg(long = "lang", short = 'l')]
        lang: Option<String>,
        /// Concatenate all converted inputs into a single output file.
        #[arg(long = "concatenate", short = 'C', default_value_t = false)]
        concatenate: bool,
    },
    /// Suite of commands for debugging configs, data, and neural models.
    Debug {
        #[command(subcommand)]
        command: DebugSubcommand,
    },
    /// Sweep component score thresholds linearly to maximize a metric.
    #[command(name = "find-threshold")]
    FindThreshold {
        /// Model name or path.
        model: String,
        /// Location of binary evaluation data in .spacy format.
        data_path: PathBuf,
        /// Name of pipeline component to examine thresholds for.
        pipe_name: String,
        /// Key of threshold attribute in component configuration.
        threshold_key: String,
        /// Metric key to optimize.
        scores_key: String,
        /// Number of linearly spaced trials in [0.0, 1.0].
        #[arg(
            long = "n-trials",
            visible_alias = "n_trials",
            short = 'n',
            default_value_t = commands::find_threshold::DEFAULT_N_TRIALS
        )]
        n_trials: usize,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Use gold preprocessing.
        #[arg(long = "gold-preproc", short = 'G', default_value_t = false)]
        gold_preproc: bool,
        /// Display verbose output.
        #[arg(long = "verbose", short = 'V', default_value_t = false)]
        verbose: bool,
    },
    /// Print info about spaCy installation or a specific pipeline.
    Info {
        /// Optional loadable spaCy pipeline name or path.
        model: Option<String>,
        /// Format output as GitHub-flavored Markdown.
        #[arg(long = "markdown", default_value_t = false)]
        markdown: bool,
        /// Suppress stdout output.
        #[arg(long = "silent", short = 's', default_value_t = false)]
        silent: bool,
        /// Comma-separated keys to exclude from output.
        #[arg(long = "exclude", short = 'e', default_value = "labels")]
        exclude: String,
        /// Print compatible download URL for the specified pipeline.
        #[arg(long = "url", short = 'u', default_value_t = false)]
        url: bool,
        /// Optional override for compatibility.json URL.
        #[arg(long = "compatibility-url")]
        compatibility_url: Option<String>,
        /// Optional override for model release base URL.
        #[arg(long = "download-url")]
        download_url: Option<String>,
        /// Optional spaCy minor compatibility version (default "3.8").
        #[arg(long = "spacy-version")]
        spacy_version: Option<String>,
    },
    /// Train or update a spaCy pipeline from a config.cfg file.
    Train {
        /// Path to config file.
        config_path: PathBuf,
        /// Output directory to store trained pipeline checkpoints.
        #[arg(long = "output", visible_alias = "output-path", short = 'o')]
        output_path: Option<PathBuf>,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// Display verbose output.
        #[arg(long = "verbose", short = 'V', default_value_t = false)]
        verbose: bool,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Dot-notation config overrides (e.g. --training.max_steps 100).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Pretrain a Tok2Vec component on unlabeled text.
    Pretrain {
        /// Path to config file.
        config_path: PathBuf,
        /// Output directory for pretrained weight checkpoints.
        output_dir: PathBuf,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// Path to pretrained weights file to resume from.
        #[arg(long = "resume-path", short = 'r')]
        resume_path: Option<PathBuf>,
        /// Explicit epoch number to resume from.
        #[arg(long = "epoch-resume")]
        epoch_resume: Option<usize>,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Skip writing model-last.bin.
        #[arg(long = "skip-last", short = 'L', default_value_t = false)]
        skip_last: bool,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Evaluate a trained pipeline on a .spacy corpus.
    Evaluate {
        /// Model name or directory path.
        model: String,
        /// Path to binary evaluation data in .spacy format.
        data_path: PathBuf,
        /// Output JSON file for metrics.
        #[arg(long = "output", short = 'o')]
        output: Option<PathBuf>,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Use gold preprocessing.
        #[arg(long = "gold-preproc", short = 'G', default_value_t = false)]
        gold_preproc: bool,
        /// Directory to output rendered displaCy HTML visualizations.
        #[arg(long = "displacy-path")]
        displacy_path: Option<PathBuf>,
        /// Maximum number of documents to render with displaCy.
        #[arg(
            long = "displacy-limit",
            default_value_t = commands::evaluate::DEFAULT_DISPLACY_LIMIT
        )]
        displacy_limit: usize,
        /// Output per-component evaluation maps.
        #[arg(long = "per-component", short = 'P', default_value_t = false)]
        per_component: bool,
        /// Spans key to evaluate in Doc.spans.
        #[arg(long = "spans-key", default_value = "sc")]
        spans_key: String,
    },
    /// Assemble and initialize a pipeline from config.cfg and save to disk.
    Assemble {
        /// Path to config file.
        config_path: PathBuf,
        /// Output directory to store assembled pipeline.
        output_path: PathBuf,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// Display verbose output.
        #[arg(long = "verbose", short = 'V', default_value_t = false)]
        verbose: bool,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Apply a trained pipeline to .spacy, .jsonl, or plain-text documents.
    Apply {
        /// Model name or directory path.
        model: String,
        /// Input file or directory.
        data_path: PathBuf,
        /// Output .spacy DocBin file path.
        output_file: PathBuf,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// Key containing text string for JSONL inputs.
        #[arg(long = "text-key", default_value = "text")]
        text_key: String,
        /// Force overwriting existing output file.
        #[arg(long = "force", short = 'F', default_value_t = false)]
        force: bool,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Batch size for pipe execution.
        #[arg(long = "batch-size", short = 'b', default_value_t = 1)]
        batch_size: usize,
        /// Number of worker threads.
        #[arg(long = "n-process", short = 'n', default_value_t = 1)]
        n_process: usize,
    },
    /// Commands for benchmarking pipelines (speed, accuracy).
    Benchmark {
        #[command(subcommand)]
        command: BenchmarkSubcommand,
    },
    /// Package a trained pipeline into a standard nested directory and deterministic .tar.gz archive.
    Package {
        /// Directory containing trained pipeline data.
        input_dir: PathBuf,
        /// Output parent directory.
        output_dir: PathBuf,
        /// Unsupported Python code file paths (rejected explicitly).
        #[arg(long = "code", short = 'c', default_value = "")]
        code_paths: String,
        /// Optional explicit meta.json path.
        #[arg(long = "meta-path", visible_alias = "meta", short = 'm')]
        meta_path: Option<PathBuf>,
        /// Package name override.
        #[arg(long = "name", short = 'n')]
        name: Option<String>,
        /// Package version override.
        #[arg(long = "version", short = 'v')]
        version: Option<String>,
        /// Build format ('sdist' or 'none'; 'wheel' is explicitly rejected).
        #[arg(long = "build", short = 'b', default_value = "sdist")]
        build: String,
        /// Force overwriting existing output package directory.
        #[arg(
            long = "force",
            short = 'f',
            visible_short_alias = 'F',
            default_value_t = false
        )]
        force: bool,
    },
    /// Download and securely install a compatible trained pipeline package.
    Download {
        /// Pipeline package name (or <name>-<ver>, URL, or local archive path with --direct; optional with --community --list).
        #[arg(required_unless_present_all = ["community", "list"])]
        model: Option<String>,
        /// Direct download of <name>-<ver>, HTTP(S) URL, or local archive file.
        #[arg(
            long = "direct",
            short = 'd',
            visible_short_alias = 'D',
            default_value_t = false
        )]
        direct: bool,
        /// Require .tar.gz sdist archive (preferred by default).
        #[arg(long = "sdist", short = 'S', default_value_t = false)]
        sdist: bool,
        /// Prefer .whl archive instead of .tar.gz.
        #[arg(long = "wheel", default_value_t = false)]
        wheel: bool,
        /// Optional custom download base URL.
        #[arg(long = "download-url", visible_alias = "url", short = 'U')]
        download_url: Option<String>,
        /// Optional custom compatibility.json URL.
        #[arg(long = "compatibility-url")]
        compatibility_url: Option<String>,
        /// Optional spaCy minor compatibility version override (default "3.8").
        #[arg(long = "spacy-version")]
        spacy_version: Option<String>,
        /// Optional explicit installation directory overriding SPACY_MODEL_DIR and default_models_dir().
        #[arg(long = "install-dir")]
        install_dir: Option<PathBuf>,
        /// Query and install from the community multilingual model registry instead of official spacy-models.
        #[arg(long = "community", default_value_t = false)]
        community: bool,
        /// List available community models in a table and exit (requires --community).
        #[arg(long = "list", default_value_t = false)]
        list: bool,
        /// Filter community model list by ISO language code (requires --community --list).
        #[arg(long = "lang")]
        lang: Option<String>,
        /// Filter community model list to commercially licensed weights only (requires --community --list).
        #[arg(long = "commercial-only", default_value_t = false)]
        commercial_only: bool,
        /// Filter community model list by origin ('mirrored' or 'cleanroom'; requires --community --list).
        #[arg(long = "origin")]
        origin: Option<String>,
        /// Filter community model list by required pipeline component name (requires --community --list).
        #[arg(long = "component")]
        component: Option<String>,
        /// Override the remote community registry.json URL (requires --community).
        #[arg(long = "registry-url")]
        registry_url: Option<String>,
        /// Inspect the bundled community registry snapshot offline (requires --community --list).
        #[arg(long = "offline", default_value_t = false)]
        offline: bool,
    },
}

#[derive(Debug, Subcommand)]
enum InitSubcommand {
    /// Generate a starter training config.cfg file.
    Config {
        /// Output config file path or '-' for stdout.
        output_file: PathBuf,
        /// Two-letter language code.
        #[arg(long = "lang", short = 'l', default_value = "en")]
        lang: String,
        /// Comma-separated trainable pipeline components.
        #[arg(long = "pipeline", short = 'p', default_value = "tagger,parser,ner")]
        pipeline: String,
        /// Optimize for 'efficiency' or 'accuracy'.
        #[arg(long = "optimize", short = 'o', default_value = "efficiency")]
        optimize: String,
        /// Configure GPU batch sizing.
        #[arg(long = "gpu", short = 'G', default_value_t = false)]
        gpu: bool,
        /// Include [pretraining] configuration sections.
        #[arg(long = "pretraining", default_value_t = false)]
        pretraining: bool,
        /// Force overwriting an existing output file.
        #[arg(long = "force", short = 'F', default_value_t = false)]
        force: bool,
    },
    /// Statically fill a partial config.cfg with default values.
    #[command(name = "fill-config")]
    FillConfig {
        /// Path to base config file.
        base_path: PathBuf,
        /// Output config file path or '-' for stdout.
        #[arg(default_value = "-")]
        output_file: PathBuf,
        /// Include [pretraining] defaults.
        #[arg(long = "pretraining", default_value_t = false)]
        pretraining: bool,
        /// Print a line-by-line diff of changes.
        #[arg(long = "diff", short = 'D', default_value_t = false)]
        diff: bool,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", visible_alias = "code-path", short = 'c')]
        code_path: Option<PathBuf>,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum DebugSubcommand {
    /// Validate a config.cfg file and inspect variables/functions.
    Config {
        /// Path to config file.
        config_path: PathBuf,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", visible_alias = "code-path", short = 'c')]
        code_path: Option<PathBuf>,
        /// Show all registered @ functions referenced in the config.
        #[arg(long = "show-functions", short = 'F', default_value_t = false)]
        show_functions: bool,
        /// Show all interpolated ${...} variables.
        #[arg(long = "show-variables", short = 'V', default_value_t = false)]
        show_variables: bool,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Analyze and validate training and development corpora.
    Data {
        /// Path to config file.
        config_path: PathBuf,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", visible_alias = "code-path", short = 'c')]
        code_path: Option<PathBuf>,
        /// Suppress warning messages.
        #[arg(long = "ignore-warnings", default_value_t = false)]
        ignore_warnings: bool,
        /// Print additional diagnostic details.
        #[arg(long = "verbose", short = 'V', default_value_t = false)]
        verbose: bool,
        /// Disable pretty formatting.
        #[arg(long = "no-format", default_value_t = false)]
        no_format: bool,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Analyze a component's neural Thinc Model through initialization, update, and prediction.
    Model {
        /// Path to config file.
        config_path: PathBuf,
        /// Pipeline component name.
        component: String,
        /// Comma-separated layer indices to inspect.
        #[arg(long = "layers", short = 'l', default_value = "")]
        layers: String,
        /// Show layer dimensions.
        #[arg(long = "dimensions", default_value_t = false)]
        dimensions: bool,
        /// Show layer parameters.
        #[arg(long = "parameters", default_value_t = false)]
        parameters: bool,
        /// Show layer gradients.
        #[arg(long = "gradients", default_value_t = false)]
        gradients: bool,
        /// Show layer attributes.
        #[arg(long = "attributes", default_value_t = false)]
        attributes: bool,
        /// Print model before initialization.
        #[arg(long = "print-step0", default_value_t = false)]
        print_step0: bool,
        /// Print model after initialization.
        #[arg(long = "print-step1", default_value_t = false)]
        print_step1: bool,
        /// Print model after training updates.
        #[arg(long = "print-step2", default_value_t = false)]
        print_step2: bool,
        /// Print final predictions.
        #[arg(long = "print-step3", default_value_t = false)]
        print_step3: bool,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Dot-notation config overrides.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum BenchmarkSubcommand {
    /// Benchmark pipeline throughput (words/s and docs/s).
    Speed {
        /// Model name or directory path.
        model: String,
        /// Path to binary evaluation data in .spacy format.
        data_path: PathBuf,
        /// Override pipeline batch size.
        #[arg(long = "batch-size", short = 'b')]
        batch_size: Option<usize>,
        /// Do not shuffle benchmark documents.
        #[arg(long = "no-shuffle", default_value_t = false)]
        no_shuffle: bool,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Number of batches to measure.
        #[arg(long = "batches", default_value_t = 50)]
        n_batches: usize,
        /// Number of warmup epochs.
        #[arg(long = "warmup", short = 'w', default_value_t = 3)]
        warmup_epochs: usize,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
    },
    /// Benchmark pipeline accuracy (alias of `spacy evaluate`).
    Accuracy {
        /// Model name or directory path.
        model: String,
        /// Path to binary evaluation data in .spacy format.
        data_path: PathBuf,
        /// Output JSON file for metrics.
        #[arg(long = "output", short = 'o')]
        output: Option<PathBuf>,
        /// Unsupported Python code file path (rejected explicitly).
        #[arg(long = "code", short = 'c')]
        code_path: Option<PathBuf>,
        /// GPU ID or -1 for CPU.
        #[arg(long = "gpu-id", short = 'g', default_value_t = -1, allow_hyphen_values = true)]
        gpu_id: i32,
        /// Use gold preprocessing.
        #[arg(long = "gold-preproc", short = 'G', default_value_t = false)]
        gold_preproc: bool,
        /// Directory to output rendered displaCy HTML visualizations.
        #[arg(long = "displacy-path")]
        displacy_path: Option<PathBuf>,
        /// Maximum number of documents to render with displaCy.
        #[arg(
            long = "displacy-limit",
            default_value_t = commands::evaluate::DEFAULT_DISPLACY_LIMIT
        )]
        displacy_limit: usize,
        /// Output per-component evaluation maps.
        #[arg(long = "per-component", short = 'P', default_value_t = false)]
        per_component: bool,
        /// Spans key to evaluate in Doc.spans.
        #[arg(long = "spans-key", default_value = "sc")]
        spans_key: String,
    },
}

/// Parses CLI arguments and executes the `spacy-resf` command-line interface
/// using the supplied [`CliIo`] streams.
///
/// Corresponds to invoking `python -m spacy <subcommand>` in Python spaCy.
///
/// # Arguments
///
/// - `args`: Argument iterator starting with the program name (`argv[0]`).
/// - `io`: Injectable stdout/stderr handles ([`CliIo::stdio`] or [`CliIo::captured`]).
///
/// # Returns
///
/// Process exit code: `0` ([`EXIT_SUCCESS`]) on success including `--help` /
/// `--version`, `1` ([`EXIT_ERROR`]) on runtime or validation failure, and `2`
/// ([`EXIT_USAGE`]) on CLI syntax error.
///
/// # Differences from Upstream
///
/// - Rejects `--code` Python module imports explicitly with exit code `1`.
/// - Exposes an in-process testable entry point without spawning subprocesses.
///
/// # Examples
///
/// ```rust
/// use spacy_cli::{CliIo, EXIT_SUCCESS, run_cli_from_args};
///
/// let (io, captured) = CliIo::captured();
/// let code = run_cli_from_args(["spacy-resf", "--version"], &io);
/// assert_eq!(code, EXIT_SUCCESS);
/// assert!(captured.stdout().contains("spacy-resf"));
/// ```
pub fn run_cli_from_args<I, T>(args: I, io: &CliIo) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let parsed = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            use clap::error::ErrorKind;
            let rendered = err.to_string();
            return match err.kind() {
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
                    if io.print(&rendered).is_err() {
                        EXIT_ERROR
                    } else {
                        EXIT_SUCCESS
                    }
                }
                _ => {
                    if io.eprintln(rendered.trim_end()).is_err() {
                        return EXIT_USAGE;
                    }
                    EXIT_USAGE
                }
            };
        }
    };

    match dispatch_command(parsed.command, io) {
        Ok(()) => EXIT_SUCCESS,
        Err(err) => {
            let formatted = format_cli_error(&err);
            if io.eprintln(&formatted).is_err() {
                return EXIT_ERROR;
            }
            EXIT_ERROR
        }
    }
}

fn dispatch_command(cmd: TopCommand, io: &CliIo) -> Result<()> {
    match cmd {
        TopCommand::Init { command } => match command {
            InitSubcommand::Config {
                output_file,
                lang,
                pipeline,
                optimize,
                gpu,
                pretraining,
                force,
            } => commands::init_config::run_init_config(
                &commands::init_config::InitConfigArgs {
                    output_file,
                    lang,
                    pipeline,
                    optimize,
                    gpu,
                    pretraining,
                    force,
                },
                io,
            ),
            InitSubcommand::FillConfig {
                base_path,
                output_file,
                pretraining,
                diff,
                code_path,
                extra,
            } => {
                let overrides = parse_config_overrides(&extra)?;
                commands::init_config::run_init_fill_config(
                    &commands::init_config::InitFillConfigArgs {
                        base_path,
                        output_file,
                        pretraining,
                        diff,
                        code_path,
                        overrides,
                    },
                    io,
                )
            }
        },
        TopCommand::Convert {
            input_path,
            output_dir,
            file_type,
            n_sents,
            seg_sents,
            model,
            morphology,
            merge_subtokens,
            converter,
            ner_map,
            lang,
            concatenate,
        } => commands::convert::run_convert(
            &commands::convert::ConvertArgs {
                input_path,
                output_dir,
                file_type,
                n_sents,
                seg_sents,
                model,
                morphology,
                merge_subtokens,
                converter,
                ner_map,
                lang,
                concatenate,
            },
            io,
        ),
        TopCommand::Debug { command } => match command {
            DebugSubcommand::Config {
                config_path,
                code_path,
                show_functions,
                show_variables,
                extra,
            } => {
                let overrides = parse_config_overrides(&extra)?;
                commands::debug_config::run_debug_config(
                    &commands::debug_config::DebugConfigArgs {
                        config_path,
                        code_path,
                        show_functions,
                        show_variables,
                        overrides,
                    },
                    io,
                )
            }
            DebugSubcommand::Data {
                config_path,
                code_path,
                ignore_warnings,
                verbose,
                no_format,
                extra,
            } => {
                let overrides = parse_config_overrides(&extra)?;
                commands::debug_data::run_debug_data(
                    &commands::debug_data::DebugDataArgs {
                        config_path,
                        code_path,
                        ignore_warnings,
                        verbose,
                        no_format,
                        overrides,
                    },
                    io,
                )
            }
            DebugSubcommand::Model {
                config_path,
                component,
                layers,
                dimensions,
                parameters,
                gradients,
                attributes,
                print_step0,
                print_step1,
                print_step2,
                print_step3,
                gpu_id,
                extra,
            } => {
                let overrides = parse_config_overrides(&extra)?;
                commands::debug_model::run_debug_model(
                    &commands::debug_model::DebugModelArgs {
                        config_path,
                        component,
                        layers,
                        dimensions,
                        parameters,
                        gradients,
                        attributes,
                        print_step0,
                        print_step1,
                        print_step2,
                        print_step3,
                        gpu_id,
                        overrides,
                    },
                    io,
                )
            }
        },
        TopCommand::FindThreshold {
            model,
            data_path,
            pipe_name,
            threshold_key,
            scores_key,
            n_trials,
            code_path,
            gpu_id,
            gold_preproc,
            verbose,
        } => commands::find_threshold::run_find_threshold(
            &commands::find_threshold::FindThresholdArgs {
                model,
                data_path,
                pipe_name,
                threshold_key,
                scores_key,
                n_trials,
                code_path,
                gpu_id,
                gold_preproc,
                verbose,
            },
            io,
        ),
        TopCommand::Info {
            model,
            markdown,
            silent,
            exclude,
            url,
            compatibility_url,
            download_url,
            spacy_version,
        } => commands::info::run_info(
            &commands::info::InfoArgs {
                model,
                markdown,
                silent,
                exclude,
                url,
                compatibility_url,
                download_url,
                spacy_version,
            },
            io,
        ),
        TopCommand::Train {
            config_path,
            output_path,
            code_path,
            verbose,
            gpu_id,
            extra,
        } => {
            let overrides = parse_config_overrides(&extra)?;
            commands::train::run_train(
                &commands::train::TrainArgs {
                    config_path,
                    output_path,
                    code_path,
                    verbose,
                    gpu_id,
                    overrides,
                },
                io,
            )
        }
        TopCommand::Pretrain {
            config_path,
            output_dir,
            code_path,
            resume_path,
            epoch_resume,
            gpu_id,
            skip_last,
            extra,
        } => {
            let overrides = parse_config_overrides(&extra)?;
            commands::pretrain::run_pretrain(
                &commands::pretrain::PretrainArgs {
                    config_path,
                    output_dir,
                    code_path,
                    resume_path,
                    epoch_resume,
                    gpu_id,
                    skip_last,
                    overrides,
                },
                io,
            )
        }
        TopCommand::Evaluate {
            model,
            data_path,
            output,
            code_path,
            gpu_id,
            gold_preproc,
            displacy_path,
            displacy_limit,
            per_component,
            spans_key,
        } => commands::evaluate::run_evaluate(
            &commands::evaluate::EvaluateArgs {
                model,
                data_path,
                output,
                code_path,
                gpu_id,
                gold_preproc,
                displacy_path,
                displacy_limit,
                per_component,
                spans_key,
            },
            io,
        ),
        TopCommand::Assemble {
            config_path,
            output_path,
            code_path,
            verbose,
            extra,
        } => {
            let overrides = parse_config_overrides(&extra)?;
            commands::assemble::run_assemble(
                &commands::assemble::AssembleArgs {
                    config_path,
                    output_path,
                    code_path,
                    verbose,
                    overrides,
                },
                io,
            )
        }
        TopCommand::Apply {
            model,
            data_path,
            output_file,
            code_path,
            text_key,
            force,
            gpu_id,
            batch_size,
            n_process,
        } => commands::apply::run_apply(
            &commands::apply::ApplyArgs {
                model,
                data_path,
                output_file,
                code_path,
                text_key,
                force,
                gpu_id,
                batch_size,
                n_process,
            },
            io,
        ),
        TopCommand::Benchmark { command } => match command {
            BenchmarkSubcommand::Speed {
                model,
                data_path,
                batch_size,
                no_shuffle,
                gpu_id,
                n_batches,
                warmup_epochs,
                code_path,
            } => commands::benchmark_speed::run_benchmark_speed(
                &commands::benchmark_speed::BenchmarkSpeedArgs {
                    model,
                    data_path,
                    batch_size,
                    no_shuffle,
                    gpu_id,
                    n_batches,
                    warmup_epochs,
                    code_path,
                },
                io,
            ),
            BenchmarkSubcommand::Accuracy {
                model,
                data_path,
                output,
                code_path,
                gpu_id,
                gold_preproc,
                displacy_path,
                displacy_limit,
                per_component,
                spans_key,
            } => commands::evaluate::run_evaluate(
                &commands::evaluate::EvaluateArgs {
                    model,
                    data_path,
                    output,
                    code_path,
                    gpu_id,
                    gold_preproc,
                    displacy_path,
                    displacy_limit,
                    per_component,
                    spans_key,
                },
                io,
            ),
        },
        TopCommand::Package {
            input_dir,
            output_dir,
            code_paths,
            meta_path,
            name,
            version,
            build,
            force,
        } => commands::package::run_package(
            &commands::package::PackageArgs {
                input_dir,
                output_dir,
                code_paths,
                meta_path,
                name,
                version,
                build,
                force,
            },
            io,
        ),
        TopCommand::Download {
            model,
            direct,
            sdist,
            wheel,
            download_url,
            compatibility_url,
            spacy_version,
            install_dir,
            community,
            list,
            lang,
            commercial_only,
            origin,
            component,
            registry_url,
            offline,
        } => commands::download::run_download(
            &commands::download::DownloadArgs {
                model,
                direct,
                sdist,
                wheel,
                download_url,
                compatibility_url,
                spacy_version,
                install_dir,
                community,
                list,
                lang,
                commercial_only,
                origin,
                component,
                registry_url,
                offline,
            },
            io,
        ),
    }
}
