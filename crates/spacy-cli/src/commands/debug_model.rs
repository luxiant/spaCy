//! `spacy debug model` subcommand.

use std::collections::BTreeMap;
use std::path::PathBuf;

use spacy::config::ConfigValue;
use spacy::error::{Result, SpacyError};
use spacy::thinc::Model;
use spacy::training::{Example, InitNlpOptions, init_nlp_with_options, update_language};
use spacy::{
    DependencyParser, EditTreeLemmatizer, EntityLinker, EntityRecognizer, Language, Morphologizer,
    Senter, SpanCategorizer, Tagger, TextCategorizer, Tok2Vec, TrainablePipe,
};

use crate::cli_io::CliIo;
use crate::commands::debug_data::load_corpus_examples;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides,
    resolve_ops_from_gpu_id, string_to_list,
};

// DD:DQ-221 — Inspect Thinc Model structure, dimensions, parameters, gradients, and training steps for debug model.

/// Arguments for `spacy debug model`.
#[derive(Debug, Clone)]
pub struct DebugModelArgs {
    /// Path to `config.cfg`.
    pub config_path: PathBuf,
    /// Pipeline component name whose neural model is analyzed.
    pub component: String,
    /// Comma-separated layer indices to print (empty = all layers).
    pub layers: String,
    /// Show layer dimensions (`-DIM`).
    pub dimensions: bool,
    /// Show layer parameters (`-PAR`).
    pub parameters: bool,
    /// Show layer gradients (`-GRAD`).
    pub gradients: bool,
    /// Show layer attributes (`-ATTR`).
    pub attributes: bool,
    /// Print model before initialization (`-P0`).
    pub print_step0: bool,
    /// Print model after initialization (`-P1`).
    pub print_step1: bool,
    /// Print model after 3 update steps (`-P2`).
    pub print_step2: bool,
    /// Print final predictions (`-P3`).
    pub print_step3: bool,
    /// GPU ID or `-1` for CPU (`-g`).
    pub gpu_id: i32,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy debug model`.
pub fn run_debug_model(args: &DebugModelArgs, io: &CliIo) -> Result<()> {
    let ops = resolve_ops_from_gpu_id(args.gpu_id)?;
    let raw_cfg = load_config_with_overrides(&args.config_path, &args.overrides)?;
    let interpolated = raw_cfg.interpolate()?;
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;

    let mut layer_filter: Vec<usize> = Vec::new();
    for item in string_to_list(&args.layers) {
        let idx: usize = item.parse().map_err(|_| {
            SpacyError::InvalidInput(format!("Invalid layer index '{item}' in --layers."))
        })?;
        layer_filter.push(idx);
    }

    // Assemble uninitialized pipeline first to inspect STEP 0.
    let mut nlp = spacy::from_config_with_options(
        &interpolated,
        spacy::FromConfigOptions {
            lang_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..spacy::FromConfigOptions::default()
        },
    )?;
    spacy::set_pipeline_ops(&mut nlp, ops.clone());

    let model_ref = extract_component_model(&nlp, &args.component)?;
    io.println(&format!(
        "Analyzing model '{}' for component '{}'",
        model_ref.name, args.component
    ))?;

    if args.print_step0 {
        io.println("=== STEP 0 - before initialization ===")?;
        print_model_details(model_ref, &layer_filter, args, io)?;
    }

    // STEP 1: Initialize pipeline with corpus or dummy examples.
    let mut initialized_nlp = init_nlp_with_options(
        &raw_cfg,
        InitNlpOptions {
            language_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ops: Some(ops),
            ..InitNlpOptions::default()
        },
    )?;

    let examples: Vec<Example> = match interpolated
        .get_section("training")
        .ok()
        .and_then(|s| s.get("train_corpus"))
        .and_then(|v| match v {
            ConfigValue::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }) {
        Some(corpus_key) => {
            let mut loaded = load_corpus_examples(&interpolated, &corpus_key, &initialized_nlp)?;
            loaded.truncate(5);
            if loaded.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Training corpus yielded 0 examples for debug model.",
                )));
            }
            loaded
        }
        None => build_dummy_examples(&initialized_nlp)?,
    };

    if args.print_step1 {
        let model_after_init = extract_component_model(&initialized_nlp, &args.component)?;
        io.println("=== STEP 1 - after initialization ===")?;
        print_model_details(model_after_init, &layer_filter, args, io)?;
    }

    // STEP 2: Run 3 training updates with dropout = 0.2.
    let mut opt = spacy::Optimizer::adam(spacy::training::AdamConfig::default())?;
    let mut losses = BTreeMap::new();
    for _ in 0..3 {
        update_language(
            &mut initialized_nlp,
            &examples,
            0.2,
            Some(&mut opt),
            Some(&mut losses),
            &[],
            &[],
        )?;
    }

    if args.print_step2 {
        let model_after_train = extract_component_model(&initialized_nlp, &args.component)?;
        io.println("=== STEP 2 - after training ===")?;
        print_model_details(model_after_train, &layer_filter, args, io)?;
    }

    // STEP 3: Run prediction on the sample texts.
    let mut preds_summary = Vec::with_capacity(examples.len());
    for ex in &examples {
        let pred_doc = initialized_nlp.call(ex.predicted.text())?;
        preds_summary.push(format!("Doc(len={})", pred_doc.len()));
    }
    if args.print_step3 {
        io.println("=== STEP 3 - prediction ===")?;
        io.println(&preds_summary.join(", "))?;
    }

    io.println("Successfully ended analysis - model looks good.")?;
    Ok(())
}

fn build_dummy_examples(nlp: &Language) -> Result<Vec<Example>> {
    let sentences = [
        "Apple is looking at buying U.K. startup for $1 billion",
        "Autonomous cars shift insurance liability toward manufacturers",
        "San Francisco considers banning sidewalk delivery robots",
        "London is a big city in the United Kingdom.",
    ];
    let mut out = Vec::with_capacity(sentences.len());
    for s in sentences {
        let pred = nlp.make_doc(s)?;
        let gold = nlp.make_doc(s)?;
        out.push(Example::new(pred, gold)?);
    }
    Ok(out)
}

fn extract_component_model<'a>(nlp: &'a Language, component: &str) -> Result<&'a Model> {
    let pipe = nlp.get_pipe(component)?;
    let any = pipe.as_any();
    if let Some(p) = any.downcast_ref::<Tok2Vec>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<Tagger>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<Morphologizer>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<Senter>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<TextCategorizer>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<SpanCategorizer>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<EditTreeLemmatizer>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<DependencyParser>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityRecognizer>() {
        return Ok(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityLinker>() {
        return Ok(p.model());
    }
    Err(SpacyError::InvalidInput(format!(
        "Component '{component}' does not hold a neural Thinc Model."
    )))
}

fn print_model_details(
    model: &Model,
    layer_filter: &[usize],
    args: &DebugModelArgs,
    io: &CliIo,
) -> Result<()> {
    for (idx, (_path, node)) in model.walk_bfs_paths().into_iter().enumerate() {
        if !layer_filter.is_empty() && !layer_filter.contains(&idx) {
            continue;
        }
        io.println(&format!("Layer {idx}: '{}'", node.name))?;
        if args.dimensions {
            for (k, v) in &node.dims {
                io.println(&format!(" - dim {k}: {v:?}"))?;
            }
        }
        if args.parameters {
            for (k, v) in &node.params {
                match v {
                    Some(arr) => io.println(&format!(" - param {k}: shape={:?}", arr.shape()))?,
                    None => io.println(&format!(" - param {k}: uninitialized"))?,
                }
            }
        }
        if args.gradients {
            for k in node.params.keys() {
                match node.get_grad(k) {
                    Some(g) => io.println(&format!(" - grad {k}: shape={:?}", g.shape()))?,
                    None => io.println(&format!(" - grad {k}: None"))?,
                }
            }
        }
        if args.attributes {
            for (k, v) in &node.attrs {
                io.println(&format!(" - attr {k}: {v:?}"))?;
            }
        }
    }
    Ok(())
}
