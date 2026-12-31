//! `spacy init config` and `spacy init fill-config` subcommands.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spacy::config::{Config, ConfigSection, ConfigValue};
use spacy::error::{Result, SpacyError};
use spacy::training::get_sourced_components;
use spacy::util::get_lang_class;

use crate::cli_io::CliIo;
use crate::common::{
    cli_language_registry, cli_training_registry_hub, load_config_with_overrides, reject_code_arg,
    string_to_list,
};

// DD:DQ-221 — Implement static init config builder and static Config::merge fill-config without runtime reflection.
// DD:rej:reflection-fill-config — Fill missing config entries statically via default_config and FactoryMeta::default_config.

/// Verbatim language-neutral spaCy v3 pretraining default configuration (`default_config_pretraining.cfg`).
pub const DEFAULT_CONFIG_PRETRAIN_STR: &str = r#"[paths]
raw_text = null

[pretraining]
max_epochs = 1000
dropout = 0.2
n_save_every = null
n_save_epoch = null
component = "tok2vec"
layer = ""
corpus = "corpora.pretrain"

[pretraining.batcher]
@batchers = "spacy.batch_by_words.v1"
size = 3000
discard_oversize = false
tolerance = 0.2
get_length = null

[pretraining.objective]
@architectures = "spacy.PretrainCharacters.v1"
maxout_pieces = 3
hidden_size = 300
n_characters = 4

[pretraining.optimizer]
@optimizers = "Adam.v1"
beta1 = 0.9
beta2 = 0.999
L2_is_weight_decay = true
L2 = 0.01
grad_clip = 1.0
use_averages = true
eps = 1e-8
learn_rate = 0.001

[corpora]

[corpora.pretrain]
@readers = "spacy.JsonlCorpus.v1"
path = ${paths.raw_text}
min_length = 5
max_length = 500
limit = 0
"#;

/// Arguments for `spacy init config`.
#[derive(Debug, Clone)]
pub struct InitConfigArgs {
    /// Destination path or `"-"` for stdout.
    pub output_file: PathBuf,
    /// Two-letter language code (default `"en"`).
    pub lang: String,
    /// Comma-separated pipeline component names (default `"tagger,parser,ner"`).
    pub pipeline: String,
    /// Optimization target: `"efficiency"` or `"accuracy"`.
    pub optimize: String,
    /// Whether the config targets GPU batching.
    pub gpu: bool,
    /// Include `[pretraining]` and `[corpora.pretrain]` sections.
    pub pretraining: bool,
    /// Overwrite an existing output file.
    pub force: bool,
}

/// Arguments for `spacy init fill-config`.
#[derive(Debug, Clone)]
pub struct InitFillConfigArgs {
    /// Input partial `.cfg` file.
    pub base_path: PathBuf,
    /// Output `.cfg` file or `"-"` for stdout.
    pub output_file: PathBuf,
    /// Include `[pretraining]` defaults.
    pub pretraining: bool,
    /// Print a line-by-line diff of filled entries.
    pub diff: bool,
    /// Unsupported Python `--code` argument (explicitly rejected).
    pub code_path: Option<PathBuf>,
    /// Trailing dot-path config overrides.
    pub overrides: BTreeMap<String, ConfigValue>,
}

/// Execute `spacy init config`.
pub fn run_init_config(args: &InitConfigArgs, io: &CliIo) -> Result<()> {
    let is_stdout = args.output_file.as_os_str() == "-";
    if !is_stdout && args.output_file.exists() && !args.force {
        return Err(SpacyError::InvalidInput(format!(
            "Output config file '{}' already exists. Pass --force / -F to overwrite.",
            args.output_file.display()
        )));
    }

    let optimize = args.optimize.as_str();
    if optimize != "efficiency" && optimize != "accuracy" {
        return Err(SpacyError::InvalidInput(format!(
            "Invalid --optimize value '{optimize}': expected 'efficiency' or 'accuracy'."
        )));
    }

    // Validate language code against active CLI language registry and built-in aliases.
    let lang_spec = resolve_cli_lang_spec(&args.lang)?;
    let lang = lang_spec.lang_code();

    let raw_components = string_to_list(&args.pipeline);
    let mut components = Vec::new();
    for comp in raw_components {
        if comp == "transformer" {
            return Err(SpacyError::InvalidInput(
                "Component 'transformer' is not supported in core spaCy Rust without the satellite spacy-transformers crate."
                    .to_string(),
            ));
        }
        if comp == "tok2vec" {
            continue;
        }
        if !components.contains(&comp) {
            components.push(comp);
        }
    }

    let cfg = build_init_config(
        lang,
        &components,
        optimize,
        args.gpu,
        args.pretraining,
        io,
        is_stdout,
    )?;
    write_config_output(&cfg, &args.output_file, is_stdout, io)
}

/// Construct a complete static training [`Config`] matching upstream non-transformer `quickstart_training.jinja`.
pub fn build_init_config(
    lang: &str,
    components: &[String],
    optimize: &str,
    gpu: bool,
    pretraining: bool,
    io: &CliIo,
    silent: bool,
) -> Result<Config> {
    let with_accuracy = optimize == "accuracy";
    let has_textcat = components
        .iter()
        .any(|c| c == "textcat" || c == "textcat_multilabel");
    let textcat_needs_features = has_textcat && with_accuracy;
    let needs_tok2vec = textcat_needs_features
        || components.iter().any(|c| {
            matches!(
                c.as_str(),
                "tagger"
                    | "morphologizer"
                    | "parser"
                    | "ner"
                    | "spancat"
                    | "spancat_singlelabel"
                    | "trainable_lemmatizer"
                    | "entity_linker"
            )
        });

    let mut full_pipeline: Vec<String> = Vec::new();
    if needs_tok2vec {
        full_pipeline.push(String::from("tok2vec"));
    }
    for comp in components {
        full_pipeline.push(comp.clone());
    }

    let factory_reg = spacy::builtin_factory_registry()?;
    for comp in &full_pipeline {
        if !factory_reg.has_factory(comp) {
            return Err(SpacyError::InvalidInput(format!(
                "Unknown pipeline component factory '{comp}' requested in --pipeline."
            )));
        }
    }

    let batch_size: i64 = if gpu { 128 } else { 1000 };
    let width: i64 = if with_accuracy { 256 } else { 96 };
    let depth: i64 = if with_accuracy { 8 } else { 4 };
    let include_static_vectors = with_accuracy;

    let mut template = String::new();
    template.push_str("[paths]\ntrain = null\ndev = null\nvectors = null\ninit_tok2vec = null\n\n");
    template.push_str("[system]\ngpu_allocator = null\n\n");

    let pipeline_json: Vec<String> = full_pipeline.iter().map(|p| format!("\"{p}\"")).collect();
    template.push_str(&format!(
        "[nlp]\nlang = \"{lang}\"\npipeline = [{}]\nbatch_size = {batch_size}\n\n[components]\n\n",
        pipeline_json.join(", ")
    ));

    if needs_tok2vec {
        template.push_str(&format!(
            "[components.tok2vec]\nfactory = \"tok2vec\"\n\n\
             [components.tok2vec.model]\n@architectures = \"spacy.Tok2Vec.v2\"\n\n\
             [components.tok2vec.model.embed]\n@architectures = \"spacy.MultiHashEmbed.v2\"\n\
             width = ${{components.tok2vec.model.encode.width}}\n\
             attrs = [\"NORM\", \"PREFIX\", \"SUFFIX\", \"SHAPE\"]\n\
             rows = [5000, 1000, 2500, 2500]\n\
             include_static_vectors = {include_static_vectors}\n\n\
             [components.tok2vec.model.encode]\n@architectures = \"spacy.MaxoutWindowEncoder.v2\"\n\
             width = {width}\ndepth = {depth}\nwindow_size = 1\nmaxout_pieces = 3\n\n"
        ));
    }

    for comp in components {
        append_component_section(&mut template, comp, with_accuracy);
    }

    template.push_str(
        "[corpora]\n\n\
         [corpora.train]\n@readers = \"spacy.Corpus.v1\"\npath = ${paths.train}\nmax_length = 0\n\n\
         [corpora.dev]\n@readers = \"spacy.Corpus.v1\"\npath = ${paths.dev}\nmax_length = 0\n\n\
         [training]\ndev_corpus = \"corpora.dev\"\ntrain_corpus = \"corpora.train\"\n\n\
         [training.optimizer]\n@optimizers = \"Adam.v1\"\n\n\
         [training.batcher]\n@batchers = \"spacy.batch_by_words.v1\"\ndiscard_oversize = false\ntolerance = 0.2\n\n\
         [training.batcher.size]\n@schedules = \"compounding.v1\"\nstart = 100\nstop = 1000\ncompound = 1.001\n\n\
         [initialize]\nvectors = ${paths.vectors}\n",
    );

    let partial = Config::from_str(&template)?;
    let mut filled = fill_config_static(&partial, pretraining, io, silent)?;

    // Ensure score_weights reflects requested components when empty.
    populate_default_score_weights(&mut filled, components);

    // Validate the resulting config by assembling a Language pipeline.
    let lang_reg = cli_language_registry()?;
    let hub = cli_training_registry_hub()?;
    let interpolated = filled.interpolate()?;
    let _nlp = spacy::from_config_with_options(
        &interpolated,
        spacy::FromConfigOptions {
            lang_registry: Some(&lang_reg),
            registry_hub: Some(&hub),
            ..spacy::FromConfigOptions::default()
        },
    )?;

    if !silent {
        io.println(&format!(
            "Generated config for lang='{lang}', pipeline=[{}], optimize='{optimize}', hardware='{}'",
            full_pipeline.join(", "),
            if gpu { "GPU" } else { "CPU" }
        ))?;
    }
    Ok(filled)
}

fn append_component_section(out: &mut String, comp: &str, with_accuracy: bool) {
    match comp {
        "morphologizer" => {
            out.push_str(
                "[components.morphologizer]\nfactory = \"morphologizer\"\nlabel_smoothing = 0.05\n\n\
                 [components.morphologizer.model]\n@architectures = \"spacy.Tagger.v2\"\nnO = null\n\n\
                 [components.morphologizer.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "tagger" => {
            out.push_str(
                "[components.tagger]\nfactory = \"tagger\"\nlabel_smoothing = 0.05\n\n\
                 [components.tagger.model]\n@architectures = \"spacy.Tagger.v2\"\nnO = null\n\n\
                 [components.tagger.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "parser" => {
            out.push_str(
                "[components.parser]\nfactory = \"parser\"\n\n\
                 [components.parser.model]\n@architectures = \"spacy.TransitionBasedParser.v2\"\n\
                 state_type = \"parser\"\nextra_state_tokens = false\nhidden_width = 128\nmaxout_pieces = 3\nuse_upper = true\nnO = null\n\n\
                 [components.parser.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "ner" => {
            out.push_str(
                "[components.ner]\nfactory = \"ner\"\n\n\
                 [components.ner.model]\n@architectures = \"spacy.TransitionBasedParser.v2\"\n\
                 state_type = \"ner\"\nextra_state_tokens = false\nhidden_width = 64\nmaxout_pieces = 2\nuse_upper = true\nnO = null\n\n\
                 [components.ner.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "spancat" => {
            out.push_str(
                "[components.spancat]\nfactory = \"spancat\"\nmax_positive = null\nspans_key = \"sc\"\nthreshold = 0.5\n\n\
                 [components.spancat.model]\n@architectures = \"spacy.SpanCategorizer.v1\"\n\n\
                 [components.spancat.model.reducer]\n@layers = \"spacy.mean_max_reducer.v1\"\nhidden_size = 128\n\n\
                 [components.spancat.model.scorer]\n@layers = \"spacy.LinearLogistic.v1\"\nnO = null\nnI = null\n\n\
                 [components.spancat.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n\
                 [components.spancat.suggester]\n@misc = \"spacy.ngram_suggester.v1\"\nsizes = [1, 2, 3]\n\n",
            );
        }
        "spancat_singlelabel" => {
            out.push_str(
                "[components.spancat_singlelabel]\nfactory = \"spancat_singlelabel\"\nnegative_weight = 1.0\nallow_overlap = true\nspans_key = \"sc\"\n\n\
                 [components.spancat_singlelabel.model]\n@architectures = \"spacy.SpanCategorizer.v1\"\n\n\
                 [components.spancat_singlelabel.model.reducer]\n@layers = \"spacy.mean_max_reducer.v1\"\nhidden_size = 128\n\n\
                 [components.spancat_singlelabel.model.scorer]\n@layers = \"Softmax.v2\"\n\n\
                 [components.spancat_singlelabel.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n\
                 [components.spancat_singlelabel.suggester]\n@misc = \"spacy.ngram_suggester.v1\"\nsizes = [1, 2, 3]\n\n",
            );
        }
        "trainable_lemmatizer" => {
            out.push_str(
                "[components.trainable_lemmatizer]\nfactory = \"trainable_lemmatizer\"\nbackoff = \"orth\"\nmin_tree_freq = 3\noverwrite = false\ntop_k = 1\n\n\
                 [components.trainable_lemmatizer.model]\n@architectures = \"spacy.Tagger.v2\"\nnO = null\nnormalize = false\n\n\
                 [components.trainable_lemmatizer.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "entity_linker" => {
            out.push_str(
                "[components.entity_linker]\nfactory = \"entity_linker\"\nincl_context = true\nincl_prior = true\n\n\
                 [components.entity_linker.get_candidates]\n@misc = \"spacy.CandidateGenerator.v1\"\n\n\
                 [components.entity_linker.model]\n@architectures = \"spacy.EntityLinker.v2\"\nnO = null\n\n\
                 [components.entity_linker.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n",
            );
        }
        "textcat" => {
            if with_accuracy {
                out.push_str(
                    "[components.textcat]\nfactory = \"textcat\"\n\n\
                     [components.textcat.model]\n@architectures = \"spacy.TextCatEnsemble.v2\"\nnO = null\n\n\
                     [components.textcat.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n\
                     [components.textcat.model.linear_model]\n@architectures = \"spacy.TextCatBOW.v3\"\nexclusive_classes = true\nlength = 262144\nngram_size = 1\nno_output_layer = false\n\n",
                );
            } else {
                out.push_str(
                    "[components.textcat]\nfactory = \"textcat\"\n\n\
                     [components.textcat.model]\n@architectures = \"spacy.TextCatBOW.v3\"\nexclusive_classes = true\nlength = 262144\nngram_size = 1\nno_output_layer = false\n\n",
                );
            }
        }
        "textcat_multilabel" => {
            if with_accuracy {
                out.push_str(
                    "[components.textcat_multilabel]\nfactory = \"textcat_multilabel\"\n\n\
                     [components.textcat_multilabel.model]\n@architectures = \"spacy.TextCatEnsemble.v2\"\nnO = null\n\n\
                     [components.textcat_multilabel.model.tok2vec]\n@architectures = \"spacy.Tok2VecListener.v1\"\nwidth = ${components.tok2vec.model.encode.width}\n\n\
                     [components.textcat_multilabel.model.linear_model]\n@architectures = \"spacy.TextCatBOW.v3\"\nexclusive_classes = false\nlength = 262144\nngram_size = 1\nno_output_layer = false\n\n",
                );
            } else {
                out.push_str(
                    "[components.textcat_multilabel]\nfactory = \"textcat_multilabel\"\n\n\
                     [components.textcat_multilabel.model]\n@architectures = \"spacy.TextCatBOW.v3\"\nexclusive_classes = false\nlength = 262144\nngram_size = 1\nno_output_layer = false\n\n",
                );
            }
        }
        other => {
            out.push_str(&format!("[components.{other}]\nfactory = \"{other}\"\n\n"));
        }
    }
}

fn populate_default_score_weights(cfg: &mut Config, components: &[String]) {
    let mut weights = ConfigSection::new();
    for comp in components {
        match comp.as_str() {
            "tagger" => {
                weights.insert("tag_acc", ConfigValue::Float(1.0));
            }
            "morphologizer" => {
                weights.insert("pos_acc", ConfigValue::Float(0.5));
                weights.insert("morph_acc", ConfigValue::Float(0.5));
            }
            "parser" => {
                weights.insert("dep_uas", ConfigValue::Float(0.5));
                weights.insert("dep_las", ConfigValue::Float(0.5));
            }
            "ner" => {
                weights.insert("ents_f", ConfigValue::Float(1.0));
            }
            "senter" | "sentencizer" => {
                weights.insert("sents_f", ConfigValue::Float(1.0));
            }
            "textcat" | "textcat_multilabel" => {
                weights.insert("cats_score", ConfigValue::Float(1.0));
            }
            "spancat" | "spancat_singlelabel" => {
                weights.insert("spans_sc_f", ConfigValue::Float(1.0));
            }
            "trainable_lemmatizer" | "lemmatizer" => {
                weights.insert("lemma_acc", ConfigValue::Float(1.0));
            }
            "entity_linker" => {
                weights.insert("nel_micro_f", ConfigValue::Float(1.0));
            }
            _ => {}
        }
    }
    if !weights.is_empty()
        && let Some(ConfigValue::Section(train_sec)) = cfg.root_mut().get_mut("training")
    {
        train_sec.insert("score_weights", ConfigValue::Section(weights));
    }
}

/// Execute `spacy init fill-config`.
pub fn run_init_fill_config(args: &InitFillConfigArgs, io: &CliIo) -> Result<()> {
    reject_code_arg(args.code_path.as_deref())?;
    let is_stdout = args.output_file.as_os_str() == "-";
    let base_cfg = load_config_with_overrides(&args.base_path, &args.overrides)?;
    let before = base_cfg.to_str()?;
    let filled = fill_config_static(&base_cfg, args.pretraining, io, is_stdout)?;
    let after = filled.to_str()?;

    if !is_stdout {
        if before == after {
            io.println("Nothing to auto-fill: base config is already complete.")?;
        } else {
            io.println("Auto-filled config with static default values.")?;
        }
        if args.diff {
            if before == after {
                io.println("No diff to show: nothing was auto-filled.")?;
            } else {
                io.println("=== START CONFIG DIFF ===")?;
                print_simple_diff(&before, &after, io)?;
                io.println("=== END CONFIG DIFF ===")?;
            }
        }
    }

    write_config_output(&filled, &args.output_file, is_stdout, io)
}

/// Statically merge language defaults, built-in factory default configs, and optional
/// `[pretraining]` defaults underneath `base_cfg`.
pub fn fill_config_static(
    base_cfg: &Config,
    pretraining: bool,
    io: &CliIo,
    silent: bool,
) -> Result<Config> {
    let lang_reg = cli_language_registry()?;
    let mut defaults = spacy::defaults::default_config()?;
    if base_cfg.get_section("nlp.tokenizer").is_err()
        && let Ok(ConfigValue::String(cfg_lang)) = base_cfg.get_value("nlp.lang")
    {
        let resolved_code = if lang_reg.contains(cfg_lang) {
            Some(cfg_lang.as_str())
        } else {
            let canon = spacy::resolve_lang_alias(cfg_lang);
            lang_reg.contains(canon).then_some(canon)
        };
        if let Some(code) = resolved_code
            && let Ok(spec) = lang_reg.get(code)
        {
            defaults = defaults.merge(&spec.defaults().config)?;
        }
    }
    let mut merged = defaults.merge(base_cfg)?;

    // Merge static FactoryMeta::default_config underneath each non-sourced component section.
    let sourced_names = get_sourced_components(base_cfg);
    let factory_reg = spacy::builtin_factory_registry()?;
    if let Some(ConfigValue::Section(comps)) = merged.root_mut().get_mut("components") {
        let comp_names: Vec<String> = comps.keys().map(str::to_string).collect();
        for name in comp_names {
            if sourced_names.contains(&name) {
                continue;
            }
            if let Some(ConfigValue::Section(comp_sec)) = comps.get(&name).cloned()
                && let Some(ConfigValue::String(factory_name)) = comp_sec.get("factory")
                && let Ok(meta) = factory_reg.get_meta(factory_name)
                && !meta.default_config.is_empty()
            {
                let mut base_comp = meta.default_config.clone();
                base_comp.insert("factory", ConfigValue::String(factory_name.clone()));
                let mut base_wrapper = Config::new();
                base_wrapper
                    .root_mut()
                    .insert("c", ConfigValue::Section(base_comp));
                let mut user_wrapper = Config::new();
                user_wrapper
                    .root_mut()
                    .insert("c", ConfigValue::Section(comp_sec));
                let combined = base_wrapper.merge(&user_wrapper)?;
                if let Some(ConfigValue::Section(final_sec)) = combined.root().get("c") {
                    comps.insert(name.clone(), ConfigValue::Section(final_sec.clone()));
                }
            }
        }
    }

    if pretraining {
        let has_tok2vec = match merged.get_value("nlp.pipeline") {
            Ok(ConfigValue::Array(items)) => items
                .iter()
                .any(|v| matches!(v, ConfigValue::String(s) if s == "tok2vec")),
            _ => false,
        };
        if !has_tok2vec && !silent {
            io.eprintln(
                "Warning: No 'tok2vec' component found in [nlp] pipeline for [pretraining].",
            )?;
        }
        let pretrain_defaults = Config::from_str(DEFAULT_CONFIG_PRETRAIN_STR)?;
        merged = pretrain_defaults.merge(&merged)?;
    }

    // Validate interpolation (and validate non-sourced pipeline assembly).
    let interpolated = merged.interpolate()?;
    if sourced_names.is_empty() {
        let hub = cli_training_registry_hub()?;
        let _nlp = spacy::from_config_with_options(
            &interpolated,
            spacy::FromConfigOptions {
                lang_registry: Some(&lang_reg),
                registry_hub: Some(&hub),
                ..spacy::FromConfigOptions::default()
            },
        )?;
    }

    Ok(merged)
}

fn resolve_cli_lang_spec(raw_lang: &str) -> Result<std::sync::Arc<dyn spacy::LanguageSpec>> {
    let lang_reg = cli_language_registry()?;
    if lang_reg.contains(raw_lang) {
        return lang_reg.get(raw_lang);
    }
    let canon = spacy::resolve_lang_alias(raw_lang);
    if lang_reg.contains(canon) {
        return lang_reg.get(canon);
    }
    get_lang_class(raw_lang)
}

fn write_config_output(
    cfg: &Config,
    output_file: &Path,
    is_stdout: bool,
    io: &CliIo,
) -> Result<()> {
    let serialized = cfg.to_str()?;
    if is_stdout {
        io.print(&serialized)?;
        if !serialized.ends_with('\n') {
            io.println("")?;
        }
    } else {
        if let Some(parent) = output_file.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        cfg.to_file(output_file)?;
        io.println(&format!("Saved config to '{}'.", output_file.display()))?;
    }
    Ok(())
}

fn print_simple_diff(before: &str, after: &str, io: &CliIo) -> Result<()> {
    let before_lines: Vec<&str> = before.lines().collect();
    let after_lines: Vec<&str> = after.lines().collect();
    for line in &before_lines {
        if !after_lines.contains(line) {
            io.println(&format!("- {line}"))?;
        }
    }
    for line in &after_lines {
        if !before_lines.contains(line) {
            io.println(&format!("+ {line}"))?;
        }
    }
    Ok(())
}
