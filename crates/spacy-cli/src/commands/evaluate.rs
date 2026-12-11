//! `spacy evaluate` (and `spacy benchmark accuracy`) subcommand delegating to
//! `spacy::evaluate_language` and `spacy_displacy` (`DQ-222`, `DQ-223`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spacy::LoadOptions;
use spacy::error::{Result, SpacyError};
use spacy::serde::write_json;
use spacy::tokens::{Doc, ExtValue, UserDataKey};
use spacy::training::{
    Corpus, CorpusConfig, ScoreMap, ScoreValue, evaluate_language, evaluate_language_per_component,
};
use spacy_displacy::{DisplacyStyle, RenderOptions, render_docs};

use crate::cli_io::CliIo;
use crate::common::{reject_code_arg, resolve_ops_from_gpu_id};

// DD:DQ-222 — Delegate evaluate 1:1 to spacy::load_with_options, Corpus, evaluate_language, and spacy_displacy.
// DD:DQ-223 — Support --output JSON, --per-component, and --displacy-path (parses.html, entities.html, spans.html).

/// Default document limit for `--displacy-path` HTML visualization output.
pub const DEFAULT_DISPLACY_LIMIT: usize = 25;

/// Arguments for `spacy evaluate` / `spacy benchmark accuracy`.
#[derive(Debug, Clone)]
pub struct EvaluateArgs {
    /// Model name or directory path.
    pub model: String,
    /// Evaluation `.spacy` DocBin file or directory path.
    pub data_path: PathBuf,
    /// Optional output JSON file path (`-o`).
    pub output: Option<PathBuf>,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Use gold preprocessing (`-G`).
    pub gold_preproc: bool,
    /// Optional output directory for displaCy HTML visualizations (`-dp`).
    pub displacy_path: Option<PathBuf>,
    /// Maximum number of documents to render with displaCy (`-dl`, default `25`).
    pub displacy_limit: usize,
    /// Output per-component evaluation maps (`-P`).
    pub per_component: bool,
    /// Spans key used when evaluating/visualizing `Doc::spans` (`-sk`, default `"sc"`).
    pub spans_key: String,
}

/// Execute `spacy evaluate`.
pub fn run_evaluate(args: &EvaluateArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;

    if !args.data_path.exists() {
        return Err(SpacyError::InvalidInput(format!(
            "Evaluation data not found: '{}'",
            args.data_path.display()
        )));
    }
    if let Some(dp) = &args.displacy_path
        && !dp.is_dir()
    {
        return Err(SpacyError::InvalidInput(format!(
            "Visualization output directory not found: '{}'",
            dp.display()
        )));
    }

    let nlp = spacy::load_with_options(
        &args.model,
        LoadOptions {
            ops: Some(ops),
            ..LoadOptions::default()
        },
    )?;

    let mut corpus_cfg = CorpusConfig::new(args.data_path.clone());
    corpus_cfg.gold_preproc = args.gold_preproc;
    let corpus = Corpus::new(corpus_cfg);
    let dev_examples = corpus.read(&nlp)?;
    if dev_examples.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Evaluation corpus '{}' yielded 0 examples.",
            args.data_path.display()
        )));
    }

    if args.per_component {
        let per_comp = evaluate_language_per_component(&nlp, &dev_examples)?;
        if let Some(out_path) = &args.output {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
                && !parent.exists()
            {
                fs::create_dir_all(parent)?;
            }
            let serializable: BTreeMap<String, BTreeMap<String, spacy::ExtValue>> = per_comp
                .iter()
                .map(|(comp, scores)| (comp.clone(), score_map_to_serializable(scores)))
                .collect();
            write_json(out_path, &serializable)?;
            io.println(&format!(
                "Saved per-component results to '{}'.",
                out_path.display()
            ))?;
        } else {
            io.eprintln("Warning: --per-component is enabled without --output JSON file.")?;
        }
    } else {
        let scores = evaluate_language(&nlp, &dev_examples)?;
        print_evaluate_summary(&scores, &args.spans_key, io)?;
        if let Some(out_path) = &args.output {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
                && !parent.exists()
            {
                fs::create_dir_all(parent)?;
            }
            let json_str = spacy::scorer::score_map_to_json_str(&scores)?;
            fs::write(out_path, json_str)?;
            io.println(&format!("Saved results to '{}'.", out_path.display()))?;
        }
    }

    if let Some(dp) = &args.displacy_path {
        let limit = args.displacy_limit.min(dev_examples.len());
        let texts: Vec<&str> = dev_examples
            .iter()
            .take(limit)
            .map(|ex| ex.reference.text())
            .collect();
        let mut docs: Vec<Doc> = Vec::with_capacity(texts.len());
        for text in texts {
            docs.push(nlp.call(text)?);
        }
        if let Some(first) = docs.first_mut() {
            first.user_data_mut().insert(
                UserDataKey::Custom(String::from("title")),
                ExtValue::String(args.model.clone()),
            );
        }
        render_evaluate_parses(&nlp, &docs, dp, &args.spans_key)?;
        io.println(&format!(
            "Generated {limit} parses as HTML in '{}'.",
            dp.display()
        ))?;
    }

    Ok(())
}

fn score_map_to_serializable(scores: &ScoreMap) -> BTreeMap<String, ExtValue> {
    match spacy::scorer::score_map_to_ext_value(scores) {
        ExtValue::Map(m) => m,
        _ => BTreeMap::new(),
    }
}

fn print_evaluate_summary(scores: &ScoreMap, spans_key: &str, io: &CliIo) -> Result<()> {
    let spans_p = format!("spans_{spans_key}_p");
    let spans_r = format!("spans_{spans_key}_r");
    let spans_f = format!("spans_{spans_key}_f");
    let metrics: [(&str, &str); 18] = [
        ("TOK", "token_acc"),
        ("TAG", "tag_acc"),
        ("POS", "pos_acc"),
        ("MORPH", "morph_acc"),
        ("LEMMA", "lemma_acc"),
        ("UAS", "dep_uas"),
        ("LAS", "dep_las"),
        ("NER P", "ents_p"),
        ("NER R", "ents_r"),
        ("NER F", "ents_f"),
        ("TEXTCAT", "cats_score"),
        ("SENT P", "sents_p"),
        ("SENT R", "sents_r"),
        ("SENT F", "sents_f"),
        ("SPAN P", spans_p.as_str()),
        ("SPAN R", spans_r.as_str()),
        ("SPAN F", spans_f.as_str()),
        ("SPEED", "speed"),
    ];

    io.println("=============================== Results ===============================")?;
    for (label, key) in metrics {
        if let Some(val) = scores.get(key) {
            let formatted = match val {
                ScoreValue::Scalar(v) => {
                    if key == "speed" {
                        format!("{v:.0}")
                    } else {
                        format!("{:.2}", v * 100.0)
                    }
                }
                ScoreValue::None => String::from("-"),
                ScoreValue::Text(s) => s.clone(),
                ScoreValue::PerTypePrf(_) | ScoreValue::PerTypeScalar(_) => {
                    String::from("(per-type)")
                }
            };
            io.println(&format!("{label:<12} {formatted}"))?;
        }
    }
    Ok(())
}

fn render_evaluate_parses(
    nlp: &spacy::Language,
    docs: &[Doc],
    output_dir: &Path,
    spans_key: &str,
) -> Result<()> {
    let doc_refs: Vec<&Doc> = docs.iter().collect();
    let factories = nlp.pipe_factories();
    let has_parser = factories
        .values()
        .any(|f| f == "parser" || f == "beam_parser");
    let has_ner = factories
        .values()
        .any(|f| f == "ner" || f == "beam_ner" || f == "entity_ruler");
    let has_spancat = factories
        .values()
        .any(|f| f == "spancat" || f == "spancat_singlelabel" || f == "span_ruler");

    if has_ner {
        let html = render_docs(
            &doc_refs,
            DisplacyStyle::Ent,
            &RenderOptions {
                page: true,
                ..RenderOptions::default()
            },
        )?;
        fs::write(output_dir.join("entities.html"), html)?;
    }
    if has_parser {
        let html = render_docs(
            &doc_refs,
            DisplacyStyle::Dep,
            &RenderOptions {
                page: true,
                compact: true,
                ..RenderOptions::default()
            },
        )?;
        fs::write(output_dir.join("parses.html"), html)?;
    }
    if has_spancat {
        let html = render_docs(
            &doc_refs,
            DisplacyStyle::Span,
            &RenderOptions {
                page: true,
                spans_key: spans_key.to_string(),
                ..RenderOptions::default()
            },
        )?;
        fs::write(output_dir.join("spans.html"), html)?;
    }
    Ok(())
}
