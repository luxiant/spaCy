//! `spacy benchmark speed` subcommand measuring throughput (WPS / DPS) with `std::time::Instant` (`DQ-222`, `DQ-223`).

use std::path::PathBuf;
use std::time::Instant;

use spacy::error::{Result, SpacyError};
use spacy::training::{Corpus, CorpusConfig};
use spacy::{LoadOptions, PipeOptions};

use crate::cli_io::CliIo;
use crate::common::{reject_code_arg, resolve_ops_from_gpu_id};

// DD:DQ-222 — Delegate benchmark speed pipeline execution to spacy::load_with_options and Language::pipe_with_options.
// DD:DQ-223 — Measure warmup and batch throughput (WPS and DPS) using std::time::Instant, rejecting empty corpus or batch_size == 0.

/// Arguments for `spacy benchmark speed`.
#[derive(Debug, Clone)]
pub struct BenchmarkSpeedArgs {
    /// Model name or directory path.
    pub model: String,
    /// Evaluation `.spacy` DocBin path.
    pub data_path: PathBuf,
    /// Optional batch size override (`-b`, must be `>= 1`).
    pub batch_size: Option<usize>,
    /// Preserve deterministic corpus order without shuffling (`--no-shuffle`).
    pub no_shuffle: bool,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Number of batches to benchmark (`--batches`, default `50`).
    pub n_batches: usize,
    /// Number of warmup epochs (`-w` / `--warmup`, default `3`).
    pub warmup_epochs: usize,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
}

/// Execute `spacy benchmark speed`.
pub fn run_benchmark_speed(args: &BenchmarkSpeedArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    if let Some(bs) = args.batch_size
        && bs == 0
    {
        return Err(SpacyError::InvalidInput(String::from(
            "--batch-size must be >= 1.",
        )));
    }
    if args.n_batches == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "--batches must be >= 1.",
        )));
    }
    if !args.data_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Benchmark data not found: '{}'",
            args.data_path.display()
        )));
    }

    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;
    let nlp = spacy::load_with_options(
        &args.model,
        LoadOptions {
            ops: Some(ops),
            ..LoadOptions::default()
        },
    )?;

    let batch_size = args.batch_size.unwrap_or(nlp.batch_size()).max(1);
    let corpus = Corpus::new(CorpusConfig::new(args.data_path.clone()));
    let examples = corpus.read(&nlp)?;
    if examples.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Cannot benchmark speed using an empty corpus.",
        )));
    }

    let source_texts: Vec<String> = examples
        .iter()
        .map(|ex| ex.reference.text().to_string())
        .collect();

    io.println(&format!(
        "Warming up for {} epoch(s) (batch_size={batch_size})...",
        args.warmup_epochs
    ))?;
    let pipe_opts = PipeOptions {
        batch_size: Some(batch_size),
        ..PipeOptions::default()
    };
    for _ in 0..args.warmup_epochs {
        let refs: Vec<&str> = source_texts.iter().map(String::as_str).collect();
        let _docs: Vec<spacy::Doc> = nlp
            .pipe_with_options(refs, pipe_opts.clone())
            .collect::<Result<Vec<_>>>()?;
    }

    io.println(&format!("Benchmarking {} batch(es)...", args.n_batches))?;
    let mut wps_samples = Vec::with_capacity(args.n_batches);
    let mut total_tokens: usize = 0;
    let mut total_docs: usize = 0;
    let mut total_secs: f64 = 0.0;
    let mut seed_state: u64 = 0x9e37_79b9_7f4a_7c15;

    for batch_idx in 0..args.n_batches {
        let mut batch_texts: Vec<&str> = Vec::with_capacity(batch_size);
        for item_idx in 0..batch_size {
            let pick = if args.no_shuffle {
                (batch_idx * batch_size + item_idx) % source_texts.len()
            } else {
                // Deterministic xorshift64* selection for reproducible CLI benchmarking.
                seed_state ^= seed_state >> 12;
                seed_state ^= seed_state << 25;
                seed_state ^= seed_state >> 27;
                let mixed = seed_state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                (mixed as usize) % source_texts.len()
            };
            batch_texts.push(source_texts[pick].as_str());
        }

        let start = Instant::now();
        let out_docs: Vec<spacy::Doc> = nlp
            .pipe_with_options(batch_texts, pipe_opts.clone())
            .collect::<Result<Vec<_>>>()?;
        let elapsed = start.elapsed().as_secs_f64().max(1e-9);
        let tokens: usize = out_docs.iter().map(spacy::Doc::len).sum();
        total_tokens += tokens;
        total_docs += out_docs.len();
        total_secs += elapsed;
        wps_samples.push((tokens as f64) / elapsed);
    }

    let mean_wps = wps_samples.iter().sum::<f64>() / (wps_samples.len() as f64);
    let overall_wps = (total_tokens as f64) / total_secs.max(1e-9);
    let overall_dps = (total_docs as f64) / total_secs.max(1e-9);

    io.println(&format!(
        "Mean: {mean_wps:.1} words/s (overall: {overall_wps:.1} WPS, {overall_dps:.1} DPS, docs={total_docs}, tokens={total_tokens})"
    ))?;
    Ok(())
}
