//! `spacy apply` subcommand delegating to `spacy::load_with_options`, `Language::pipe_with_options`,
//! and `DocBin::to_disk` (`DQ-222`, `DQ-223`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spacy::error::{Result, SpacyError};
use spacy::serde::json_loads;
use spacy::tokens::{DocBin, ExtValue};
use spacy::{LoadOptions, PipeOptions};

use crate::cli_io::CliIo;
use crate::common::{reject_code_arg, resolve_ops_from_gpu_id, walk_directory};

// DD:DQ-222 — Delegate apply 1:1 to spacy::load_with_options and Language::pipe_with_options with --code rejection.
// DD:DQ-223 — Support .spacy, .jsonl (--text-key), and plain-text inputs, writing DocBin(store_user_data=true).

/// Arguments for `spacy apply`.
#[derive(Debug, Clone)]
pub struct ApplyArgs {
    /// Model name or directory path.
    pub model: String,
    /// Input file or directory (`.spacy`, `.jsonl`, or plain text).
    pub data_path: PathBuf,
    /// Output `.spacy` file path.
    pub output_file: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// JSONL field name containing document text (`-tk`, default `"text"`).
    pub text_key: String,
    /// Overwrite existing output file (`-F`).
    pub force: bool,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Pipe batch size (`-b`, default `1`, must be `>= 1`).
    pub batch_size: usize,
    /// Number of worker threads (`-n`, default `1`, must be `>= 1`).
    pub n_process: usize,
}

/// Execute `spacy apply`.
pub fn run_apply(args: &ApplyArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    if args.batch_size == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "--batch-size must be >= 1.",
        )));
    }
    if args.n_process == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "--n-process must be >= 1.",
        )));
    }

    let mut out_path = args.output_file.clone();
    if out_path.extension().is_none() {
        out_path.set_extension("spacy");
    }
    if out_path.exists() && !args.force {
        return Err(SpacyError::InvalidInput(format!(
            "Output file '{}' already exists. Set --force / -F to overwrite.",
            out_path.display()
        )));
    }
    if !args.data_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Data path not found: '{}'",
            args.data_path.display()
        )));
    }

    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;
    let paths = walk_directory(&args.data_path, None)?;
    if paths.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "No input files found in '{}'.",
            args.data_path.display()
        )));
    }

    let nlp = spacy::load_with_options(
        &args.model,
        LoadOptions {
            ops: Some(ops),
            ..LoadOptions::default()
        },
    )?;

    let mut texts: Vec<String> = Vec::new();
    for path in &paths {
        match path.extension().and_then(|e| e.to_str()) {
            Some("spacy") => {
                let db = DocBin::from_disk(path)?;
                let docs = db.get_docs(std::sync::Arc::clone(nlp.vocab()))?;
                for doc in docs {
                    texts.push(doc.text().to_string());
                }
            }
            Some("jsonl") => {
                let raw = fs::read_to_string(path)?;
                for (line_no, line) in raw.lines().enumerate() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let obj: BTreeMap<String, ExtValue> = json_loads(trimmed)?;
                    match obj.get(&args.text_key) {
                        Some(ExtValue::String(s)) => texts.push(s.clone()),
                        _ => {
                            return Err(SpacyError::InvalidInput(format!(
                                "'{}' line {} does not contain string field '{}'.",
                                path.display(),
                                line_no + 1,
                                args.text_key
                            )));
                        }
                    }
                }
            }
            _ => {
                let raw = fs::read_to_string(path)?;
                texts.push(raw);
            }
        }
    }

    if texts.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Input '{}' yielded 0 documents to process.",
            args.data_path.display()
        )));
    }

    let pipe_opts = PipeOptions {
        batch_size: Some(args.batch_size),
        n_process: args.n_process,
        ..PipeOptions::default()
    };
    let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let docs: Vec<spacy::Doc> = nlp
        .pipe_with_options(text_refs, pipe_opts)
        .collect::<Result<Vec<_>>>()?;

    let mut out_bin = DocBin::with_options(DocBin::new().attrs(), true)?;
    for doc in &docs {
        out_bin.add(doc)?;
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    out_bin.to_disk(&out_path)?;
    io.println(&format!(
        "Applied pipeline '{}' to {} document(s) -> '{}'.",
        args.model,
        docs.len(),
        out_path.display()
    ))?;
    Ok(())
}
