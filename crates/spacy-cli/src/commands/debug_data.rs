//! `spacy debug data` subcommand.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use spacy::attrs::AttrId;
use spacy::config::{ConfigSection, ConfigValue};
use spacy::error::{Result, SpacyError};
use spacy::training::{
    Corpus, CorpusConfig, Example, InitNlpOptions, JsonlCorpus, PlainTextCorpus,
    get_sourced_components, init_nlp_with_options,
};

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
};

// DD:DQ-221 — Validate training and development corpora against upstream spaCy debug data thresholds.

/// Minimum expected occurrences per NER / span label.
pub const NEW_LABEL_THRESHOLD: usize = 50;
/// Minimum expected occurrences per dependency label.
pub const DEP_LABEL_THRESHOLD: usize = 20;
/// Minimum required examples to train a new blank pipeline (below this is an error).
pub const BLANK_MODEL_MIN_THRESHOLD: usize = 100;
/// Recommended minimum examples to train a new blank pipeline (below this is a warning).
pub const BLANK_MODEL_THRESHOLD: usize = 2000;

/// Arguments for `spacy debug data`.
#[derive(Debug, Clone)]
pub struct DebugDataArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Suppress warning lines in output.
    pub ignore_warnings: bool,
    /// Print additional diagnostic details.
    pub verbose: bool,
    /// Disable decorative formatting.
    pub no_format: bool,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy debug data`.
pub fn run_debug_data(args: &DebugDataArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;
    let sourced = get_sourced_components(&raw_cfg);
    let interpolated = raw_cfg.interpolate()?;

    let train_sec = interpolated
        .get_section("training")
        .map_err(|_| SpacyError::Config(String::from("Missing [training] section in config.")))?;
    let train_corpus_key = expect_non_empty_str(train_sec, "train_corpus")?;
    let dev_corpus_key = expect_non_empty_str(train_sec, "dev_corpus")?;

    let mut good_count = 0usize;
    let mut warn_count = 0usize;
    let mut fail_count = 0usize;

    let mut record_good = |msg: &str| -> Result<()> {
        good_count += 1;
        io.println(&format!("[OK] {msg}"))
    };
    let mut record_warn = |msg: &str| -> Result<()> {
        warn_count += 1;
        if !args.ignore_warnings {
            io.println(&format!("[WARN] {msg}"))?;
        }
        Ok(())
    };
    let mut record_fail = |msg: &str| -> Result<()> {
        fail_count += 1;
        io.println(&format!("[FAIL] {msg}"))
    };

    io.println("========================= Data file validation =========================")?;
    let nlp = init_nlp_with_options(
        &raw_cfg,
        InitNlpOptions {
            language_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..InitNlpOptions::default()
        },
    )?;
    record_good("Pipeline can be initialized with data")?;

    let train_examples = load_corpus_examples(&interpolated, &train_corpus_key, &nlp)?;
    let dev_examples = load_corpus_examples(&interpolated, &dev_corpus_key, &nlp)?;
    record_good("Corpus is loadable")?;

    io.println("============================ Training stats ============================")?;
    io.println(&format!("Language: {}", nlp.lang()))?;
    io.println(&format!(
        "Training pipeline: {}",
        nlp.pipe_names().join(", ")
    ))?;
    io.println(&format!("{} training docs", train_examples.len()))?;
    io.println(&format!("{} evaluation docs", dev_examples.len()))?;

    if train_examples.is_empty() {
        record_fail("No training docs")?;
    }
    if dev_examples.is_empty() {
        record_fail("No evaluation docs")?;
    }

    let train_texts: BTreeSet<&str> = train_examples
        .iter()
        .map(|ex| ex.reference.text())
        .collect();
    let dev_texts: BTreeSet<&str> = dev_examples.iter().map(|ex| ex.reference.text()).collect();
    let overlap = train_texts.intersection(&dev_texts).count();
    if overlap > 0 {
        record_warn(&format!(
            "{overlap} training examples also in evaluation data"
        ))?;
    } else {
        record_good("No overlap between training and evaluation data")?;
    }

    if sourced.is_empty() && train_examples.len() < BLANK_MODEL_THRESHOLD {
        let msg = format!(
            "Low number of examples to train a new pipeline ({})",
            train_examples.len()
        );
        if train_examples.len() < BLANK_MODEL_MIN_THRESHOLD {
            record_fail(&msg)?;
        } else {
            record_warn(&msg)?;
        }
    }

    // Vocab & tokenization alignment stats.
    io.println("=========================== Vocab & Vectors ============================")?;
    let mut total_words = 0usize;
    let mut unique_words = BTreeSet::new();
    let mut misaligned_train = 0usize;
    for ex in &train_examples {
        for tok in ex.reference.iter() {
            total_words += 1;
            unique_words.insert(tok.text().to_string());
        }
        let align = ex.alignment();
        let lengths = align.y2x.lengths.as_slice()?;
        for i in 0..ex.reference.len() {
            if lengths.get(i).copied().unwrap_or(0) == 0 {
                misaligned_train += 1;
            }
        }
    }
    io.println(&format!(
        "{total_words} total word(s) in the data ({} unique)",
        unique_words.len()
    ))?;
    if misaligned_train > 0 {
        record_warn(&format!(
            "{misaligned_train} misaligned tokens in the training data"
        ))?;
    }

    let factories = nlp.pipe_factories();
    let factory_set: BTreeSet<&str> = factories.values().map(String::as_str).collect();

    // NER checks.
    if factory_set.contains("ner") || factory_set.contains("beam_ner") {
        io.println("======================= Named Entity Recognition =======================")?;
        let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut ws_ents = 0usize;
        for ex in &train_examples {
            for ent in ex.reference.ents() {
                let text = ent.text();
                if text.trim().is_empty()
                    || text.starts_with(char::is_whitespace)
                    || text.ends_with(char::is_whitespace)
                {
                    ws_ents += 1;
                }
                let lbl = ent.label_()?.to_string();
                *label_counts.entry(lbl).or_insert(0) += 1;
            }
        }
        if ws_ents > 0 {
            record_fail(&format!("{ws_ents} invalid whitespace entity spans"))?;
        } else {
            record_good("No entities consisting of or starting/ending with whitespace")?;
        }
        let mut low_ner = false;
        for (lbl, cnt) in &label_counts {
            if lbl.is_empty() {
                record_fail("Empty entity label found in train data")?;
            }
            if *cnt <= NEW_LABEL_THRESHOLD {
                record_warn(&format!("Low number of examples for label '{lbl}' ({cnt})"))?;
                low_ner = true;
            }
        }
        if !low_ner && !label_counts.is_empty() {
            record_good("Good amount of examples for all NER labels")?;
        }
    }

    // Tagger checks.
    if factory_set.contains("tagger") {
        io.println("======================== Part-of-speech Tagging ========================")?;
        let mut tag_counts: BTreeMap<String, usize> = BTreeMap::new();
        for ex in &train_examples {
            for tok in ex.reference.iter() {
                let tag = tok.tag_()?;
                if !tag.is_empty() {
                    *tag_counts.entry(tag.to_string()).or_insert(0) += 1;
                }
            }
        }
        io.println(&format!("{} tag label(s) in train data", tag_counts.len()))?;
        if tag_counts.len() > 1 {
            let total: f64 = tag_counts.values().sum::<usize>() as f64;
            let entropy: f64 = tag_counts
                .values()
                .map(|&c| {
                    let p = (c as f64) / total;
                    if p > 0.0 { -p * p.log2() } else { 0.0 }
                })
                .sum();
            let norm_entropy = entropy / (tag_counts.len() as f64).log2();
            if args.verbose {
                io.println(&format!("{norm_entropy:.4} normalized tag label entropy"))?;
            }
        }
    }

    // Parser checks.
    if factory_set.contains("parser") || factory_set.contains("beam_parser") {
        io.println("========================== Dependency Parsing ==========================")?;
        let mut dep_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut n_sents = 0usize;
        for ex in &train_examples {
            let doc = &ex.reference;
            if let Ok(sents) = doc.sents() {
                n_sents += sents.len();
            }
            if doc.has_annotation(AttrId::Dep) {
                for tok in doc.iter() {
                    let dep = tok.dep_()?;
                    if !dep.is_empty() {
                        *dep_counts.entry(dep.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        let sents_per_doc = if train_examples.is_empty() {
            0.0
        } else {
            (n_sents as f64) / (train_examples.len() as f64)
        };
        if sents_per_doc < 1.1 && !train_examples.is_empty() {
            record_warn(&format!(
                "Training data contains {sents_per_doc:.2} sentences per document (< 1.1)."
            ))?;
        }
        for (lbl, cnt) in &dep_counts {
            if *cnt <= DEP_LABEL_THRESHOLD {
                record_warn(&format!(
                    "Low number of examples for dep label '{lbl}' ({cnt})"
                ))?;
            }
        }
    }

    // TextCat checks.
    if factory_set.contains("textcat") {
        io.println("================ Text Classification (Exclusive Classes) ===============")?;
        let mut labels = BTreeSet::new();
        let mut bad_vals = 0usize;
        let mut multilabel_docs = 0usize;
        for ex in train_examples.iter().chain(dev_examples.iter()) {
            let cats = ex.reference.cats();
            let mut positives = 0usize;
            for (k, &v) in cats {
                labels.insert(k.clone());
                if (v - 0.0).abs() > 1e-9 && (v - 1.0).abs() > 1e-9 {
                    bad_vals += 1;
                }
                if (v - 1.0).abs() <= 1e-9 {
                    positives += 1;
                }
            }
            if !cats.is_empty() && positives != 1 {
                multilabel_docs += 1;
            }
        }
        if labels.len() < 2 {
            record_fail("Exclusive 'textcat' requires at least 2 labels.")?;
        }
        if bad_vals > 0 {
            record_fail("Unsupported values for cats: expected 0.0 or 1.0.")?;
        }
        if multilabel_docs > 0 {
            record_fail("Data contains non-exclusive cats; use 'textcat_multilabel'.")?;
        }
    }

    io.println("=============================== Summary ================================")?;
    io.println(&format!(
        "{good_count} checks passed, {warn_count} warnings, {fail_count} errors"
    ))?;

    if fail_count > 0 {
        return Err(SpacyError::InvalidInput(format!(
            "debug data failed with {fail_count} error(s)."
        )));
    }
    Ok(())
}

fn expect_non_empty_str(sec: &ConfigSection, key: &str) -> Result<String> {
    match sec.get(key) {
        Some(ConfigValue::String(s)) if !s.is_empty() => Ok(s.clone()),
        other => Err(SpacyError::Config(format!(
            "Expected non-empty string for '{key}', got {other:?}."
        ))),
    }
}

pub(crate) fn load_corpus_examples(
    config: &spacy::config::Config,
    dot_path: &str,
    nlp: &spacy::Language,
) -> Result<Vec<Example>> {
    let sec = config.get_section(dot_path)?;
    let reader_name = match sec.get("@readers") {
        Some(ConfigValue::String(s)) => s.as_str(),
        other => {
            return Err(SpacyError::Config(format!(
                "Section '[{dot_path}]' missing '@readers', got {other:?}."
            )));
        }
    };
    let path_str = match sec.get("path") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.as_str(),
        other => {
            return Err(SpacyError::Config(format!(
                "Section '[{dot_path}]' missing valid corpus path, got {other:?}."
            )));
        }
    };
    let limit = match sec.get("limit") {
        Some(ConfigValue::Int(v)) if *v > 0 => *v as usize,
        _ => 0,
    };
    let max_length = match sec.get("max_length") {
        Some(ConfigValue::Int(v)) if *v > 0 => *v as usize,
        _ => 0,
    };
    let gold_preproc = matches!(sec.get("gold_preproc"), Some(ConfigValue::Bool(true)));

    let mut cfg = CorpusConfig::new(PathBuf::from(path_str));
    cfg.limit = limit;
    cfg.gold_preproc = gold_preproc;
    cfg.max_length = max_length;

    match reader_name {
        "spacy.Corpus.v1" => Corpus::new(cfg).read(nlp),
        "spacy.JsonlCorpus.v1" => {
            let min_length = match sec.get("min_length") {
                Some(ConfigValue::Int(v)) if *v > 0 => *v as usize,
                _ => 0,
            };
            JsonlCorpus::new(path_str, min_length, max_length, limit).read(nlp)
        }
        "spacy.PlainTextCorpus.v1" => {
            let min_length = match sec.get("min_length") {
                Some(ConfigValue::Int(v)) if *v > 0 => *v as usize,
                _ => 0,
            };
            let mut docs = PlainTextCorpus::new(path_str, min_length, max_length).read(nlp)?;
            if limit > 0 {
                docs.truncate(limit);
            }
            Ok(docs)
        }
        other => Err(SpacyError::Registry(format!(
            "Unsupported corpus reader '@readers = \"{other}\"' at '[{dot_path}]'."
        ))),
    }
}
