//! `spacy find-threshold` subcommand (`DQ-221`).

use std::path::PathBuf;

use spacy::error::{Result, SpacyError};
use spacy::training::{Corpus, CorpusConfig, ScoreValue, evaluate_language};
use spacy::{EntityLinker, LoadOptions, SpanCategorizer, TextCategorizer};

use crate::cli_io::CliIo;
use crate::common::{reject_code_arg, resolve_ops_from_gpu_id};

// DD:DQ-221 — Sweep threshold linearly in [0.0, 1.0] across n_trials and optimize the requested numeric score key.

/// Default number of threshold trials matching upstream `find_threshold.py`.
pub const DEFAULT_N_TRIALS: usize = 11;

/// Arguments for `spacy find-threshold`.
#[derive(Debug, Clone)]
pub struct FindThresholdArgs {
    /// Model name or directory path.
    pub model: String,
    /// Evaluation `.spacy` DocBin path.
    pub data_path: PathBuf,
    /// Pipeline component name whose threshold is swept.
    pub pipe_name: String,
    /// Configuration threshold key (e.g. `"threshold"`).
    pub threshold_key: String,
    /// Numeric metric key in evaluation scores to maximize.
    pub scores_key: String,
    /// Number of linearly spaced trials in `[0.0, 1.0]` (default `11`).
    pub n_trials: usize,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Use gold preprocessing when reading the corpus (`-G`).
    pub gold_preproc: bool,
    /// Verbose logging (`-V`).
    pub verbose: bool,
}

/// Execute `spacy find-threshold`.
pub fn run_find_threshold(args: &FindThresholdArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    if args.n_trials == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "--n-trials must be at least 1.",
        )));
    }
    if !args.data_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Evaluation data not found: '{}'",
            args.data_path.display()
        )));
    }

    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;
    let mut nlp = spacy::load_with_options(
        &args.model,
        LoadOptions {
            ops: Some(ops),
            ..LoadOptions::default()
        },
    )?;

    if !nlp.has_component(&args.pipe_name) {
        return Err(SpacyError::domain(
            "E001",
            format!(
                "No component '{}' found in pipeline. Available names: {:?}",
                args.pipe_name,
                nlp.component_names()
            ),
        ));
    }

    // Warn when sweeping threshold on exclusive TextCategorizer (matches upstream behavior).
    if let Ok(tc) = nlp.get_pipe_as::<TextCategorizer>(&args.pipe_name)
        && tc.exclusive_classes()
    {
        io.eprintln(
            "Warning: Exclusive 'textcat' does not use a classification threshold; all trials will yield identical scores.",
        )?;
    }

    let mut corpus_cfg = CorpusConfig::new(args.data_path.clone());
    corpus_cfg.gold_preproc = args.gold_preproc;
    let corpus = Corpus::new(corpus_cfg);
    let examples = corpus.read(&nlp)?;
    if examples.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Evaluation corpus '{}' yielded 0 examples.",
            args.data_path.display()
        )));
    }

    io.println(&format!(
        "Optimizing '{}' for component '{}' with {} trials.",
        args.scores_key, args.pipe_name, args.n_trials
    ))?;
    io.println(&format!("{:<12} {:<12}", "Threshold", args.scores_key))?;

    let mut best_threshold = 0.0_f64;
    let mut best_score = f64::NEG_INFINITY;
    let mut all_scores = Vec::with_capacity(args.n_trials);

    for trial in 0..args.n_trials {
        let threshold = if args.n_trials == 1 {
            0.5_f64
        } else {
            (trial as f64) / ((args.n_trials - 1) as f64)
        };
        apply_component_threshold(
            &mut nlp,
            &args.pipe_name,
            &args.threshold_key,
            threshold as f32,
        )?;

        let eval = evaluate_language(&nlp, &examples)?;
        let score_val = eval.get(&args.scores_key).ok_or_else(|| {
            let keys: Vec<String> = eval.keys().cloned().collect();
            SpacyError::InvalidInput(format!(
                "Score key '{}' not found in evaluation results. Available keys: {:?}",
                args.scores_key, keys
            ))
        })?;
        let numeric = match score_val {
            ScoreValue::Scalar(v) => *v,
            _ => {
                return Err(SpacyError::InvalidInput(format!(
                    "Score for key '{}' is not a numeric scalar.",
                    args.scores_key
                )));
            }
        };

        io.println(&format!("{threshold:<12.3} {numeric:<12.3}"))?;
        all_scores.push(numeric);
        if numeric > best_score {
            best_score = numeric;
            best_threshold = threshold;
        }
    }

    let all_equal = all_scores
        .first()
        .is_some_and(|&first| all_scores.iter().all(|&s| (s - first).abs() <= 1e-12));
    if all_equal {
        io.eprintln("Warning: All scores are identical across evaluated thresholds.")?;
    } else {
        io.println(&format!(
            "\nBest threshold: {best_threshold:.4} with {} value of {best_score:.4}.",
            args.scores_key
        ))?;
    }
    Ok(())
}

fn apply_component_threshold(
    nlp: &mut spacy::Language,
    pipe_name: &str,
    threshold_key: &str,
    threshold: f32,
) -> Result<()> {
    if threshold_key != "threshold" {
        return Err(SpacyError::InvalidInput(format!(
            "Unsupported threshold_key '{threshold_key}' for component '{pipe_name}': expected 'threshold'."
        )));
    }
    let pipe = nlp.get_pipe_mut(pipe_name)?;
    let any = pipe.as_any_mut();
    if let Some(tc) = any.downcast_mut::<TextCategorizer>() {
        return tc.set_threshold(threshold);
    }
    if let Some(sc) = any.downcast_mut::<SpanCategorizer>() {
        return sc.set_threshold(threshold);
    }
    if let Some(el) = any.downcast_mut::<EntityLinker>() {
        return el.set_threshold(Some(threshold));
    }
    Err(SpacyError::InvalidInput(format!(
        "Component '{pipe_name}' does not support configurable score thresholds."
    )))
}
