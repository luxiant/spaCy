//! Explicit, global-singleton-free registration for all three spaCy registries
//! (`FactoryRegistry`, `RegistryHub`, `TrainingDispatchRegistry`) plus convenience entry points
//! (`blank`, `from_config`, `load_from_disk`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::{FactoryContext, FactoryRegistry};
use spacy_ml::pipeline::connect_tok2vec_listeners;
use spacy_ml::thinc::model::Model;
use spacy_training::callbacks::BeforeUpdateCallback;
use spacy_training::traits::TrainingDispatchRegistry;

use crate::architectures::{
    CuratedEncoderSpec, PieceEncoderKind, PieceEncoderSpec, TransformerModelSpec,
    WithStridedSpansSpec, build_last_transformer_layer_listener_v1,
    build_scalar_weighting_listener_v1, build_tok2vec_transformer,
    build_transformer_layers_listener_v1, build_transformer_listener_v1, pooling_kind_from_model,
    scalar_weight_spec_from_model,
};
use crate::backend::TrfDevice;
use crate::encoders::{
    EncoderActivation, EncoderArchitecture, EncoderBackbone, EncoderConfig, EncoderLoader,
};
use crate::hf_pipelines::{
    AggregationStrategy, DEFAULT_HF_REVISION, DEFAULT_TOKEN_STRIDE, HFTextClassificationPipe,
    HFTokenClassificationPipe, ScoreMode, TextCatAnnotate, TokenCatAnnotate,
    hf_text_pipe_factory_meta, hf_token_pipe_factory_meta, parse_alignment_mode,
};
use crate::pipeline::{
    AnnotationSetter, CuratedTransformer, DEFAULT_CURATED_BATCH_SIZE, DEFAULT_CURATED_STRIDE,
    DEFAULT_CURATED_WINDOW, DEFAULT_MAX_BATCH_ITEMS, NULL_ANNOTATION_SETTER_FACTORY, Transformer,
    build_default_offline_curated_transformer, build_default_offline_transformer,
    connect_transformer_listeners, curated_transformer_factory_meta, transformer_factory_meta,
};
use crate::pooling::{
    DEFAULT_SCALAR_WEIGHT_DROPOUT, PoolingKind, build_pooling_model, build_scalar_weight_model,
};
use crate::span_getters::SpanGetter;
use crate::tokenization::{SentencePieceAdapter, SubwordTokenizer, TruncationPolicy};

// DD:DQ-289 — Register built-in SpanGetter factories explicitly without global singletons.
// DD:DQ-292 — Register @misc/@span_getters span getters and @layers pooling + ScalarWeight factories in RegistryHub.
// DD:DQ-305 — Provide explicit 3-registry builders (FactoryRegistry, RegistryHub, TrainingDispatchRegistry) and convenience entry points (blank, from_config, load_from_disk) with automatic listener wiring.
// DD:DQ-311 — Register hf_text_pipe and hf_token_pipe in FactoryRegistry (4 total) and as scorable-only components in TrainingDispatchRegistry.

/// Registry name for [`SpanGetter::DocSpans`].
pub const DOC_SPANS_FACTORY: &str = "spacy-transformers.doc_spans.v1";
/// Registry name for [`SpanGetter::SentSpans`].
pub const SENT_SPANS_FACTORY: &str = "spacy-transformers.sent_spans.v1";
/// Registry name for [`SpanGetter::StridedSpans`].
pub const STRIDED_SPANS_FACTORY: &str = "spacy-transformers.strided_spans.v1";
/// Registry name for [`crate::pooling::ScalarWeight`].
pub const SCALAR_WEIGHT_FACTORY: &str = "spacy-curated-transformers.ScalarWeight.v1";
/// Registry name for `gradual_transformer_unfreezing.v1`.
pub const GRADUAL_UNFREEZING_CALLBACK: &str =
    "spacy-curated-transformers.gradual_transformer_unfreezing.v1";

/// Model loader action resolved from `@model_loaders` in `[initialize.components.<name>]`.
#[derive(Debug, Clone)]
pub enum ModelLoaderSpec {
    /// Load encoder weights from a local Hugging Face directory (or optional `hub` repo).
    HfEncoder {
        /// Local directory path or Hugging Face model repository identifier.
        name: String,
        /// Optional Hugging Face revision (default `"main"`).
        revision: Option<String>,
    },
    /// Load a tokenizer from a local Hugging Face directory or `tokenizer.json`.
    HfPieceEncoder {
        /// Local directory path, `tokenizer.json` path, or Hub repository identifier.
        name: String,
        /// Optional revision.
        revision: Option<String>,
    },
    /// Load a `curated-tokenizers` WordPiece vocabulary (`vocab.txt`).
    Wordpiece {
        /// Path to `vocab.txt`.
        path: PathBuf,
    },
    /// Load a `curated-tokenizers` Byte-BPE vocabulary (`vocab.json` + `merges.txt`).
    ByteBpe {
        /// Path to `vocab.json`.
        vocab_path: PathBuf,
        /// Path to `merges.txt`.
        merges_path: PathBuf,
    },
    /// Load a SentencePiece `.model` binary or `(piece, score)` table.
    Sentencepiece {
        /// Path to `.model` or piece table file.
        path: PathBuf,
        /// Optional Fairseq adapter.
        adapter: SentencePieceAdapter,
    },
    /// Load a `.safetensors` checkpoint (strictly rejecting `.bin`/`.pt` pickle files).
    SafeTensorsCheckpoint {
        /// Path to `.safetensors` weights file.
        path: PathBuf,
    },
}

// ---------------------------------------------------------------------------
// Config parameter extraction helpers
// ---------------------------------------------------------------------------

fn req_usize(sec: &ResolvedSection, key: &str) -> Result<usize> {
    match sec.get_value(key) {
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v).map_err(|_| {
            SpacyError::Config(format!("integer parameter '{key}' ({v}) overflows usize"))
        }),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required integer parameter '{key}'"
        ))),
    }
}

fn opt_usize(sec: &ResolvedSection, key: &str, default: usize) -> Result<usize> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v).map_err(|_| {
            SpacyError::Config(format!("integer parameter '{key}' ({v}) overflows usize"))
        }),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_usize_opt(sec: &ResolvedSection, key: &str) -> Result<Option<usize>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v)
            .map(Some)
            .map_err(|_| SpacyError::Config(format!("integer parameter '{key}' overflows usize"))),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer or null for '{key}', got {other:?}"
        ))),
    }
}

fn opt_u64(sec: &ResolvedSection, key: &str, default: u64) -> Result<u64> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => Ok(*v as u64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_f32(sec: &ResolvedSection, key: &str, default: f32) -> Result<f32> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(v)) if v.is_finite() => Ok(*v as f32),
        Some(ConfigValue::Int(v)) => Ok(*v as f32),
        Some(other) => Err(SpacyError::Config(format!(
            "expected finite float for '{key}', got {other:?}"
        ))),
    }
}

fn opt_f64(sec: &ResolvedSection, key: &str, default: f64) -> Result<f64> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(v)) if v.is_finite() => Ok(*v),
        Some(ConfigValue::Int(v)) => Ok(*v as f64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected finite float for '{key}', got {other:?}"
        ))),
    }
}

fn opt_bool(sec: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(b)) => Ok(*b),
        Some(other) => Err(SpacyError::Config(format!(
            "expected bool for '{key}', got {other:?}"
        ))),
    }
}

fn req_string(sec: &ResolvedSection, key: &str) -> Result<String> {
    match sec.get_value(key) {
        Some(ConfigValue::String(s)) if !s.trim().is_empty() => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-empty string for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required string parameter '{key}'"
        ))),
    }
}

fn opt_string(sec: &ResolvedSection, key: &str, default: &str) -> Result<String> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(String::from(default)),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
        ))),
    }
}

fn opt_string_opt(sec: &ResolvedSection, key: &str) -> Result<Option<String>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(s)) if s.trim().is_empty() => Ok(None),
        Some(ConfigValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string or null for '{key}', got {other:?}"
        ))),
    }
}

fn opt_section(sec: &ResolvedSection, key: &str) -> Result<ConfigSection> {
    if let Some(sub) = sec.get_section(key) {
        let mut out = ConfigSection::new();
        for k in sub.keys() {
            if let Some(v) = sub.get_value(k) {
                out.insert(k, v.clone());
            }
        }
        return Ok(out);
    }
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(ConfigSection::new()),
        Some(ConfigValue::Section(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected section for '{key}', got {other:?}"
        ))),
    }
}

fn extract_pooling_arg(sec: &ResolvedSection, key: &str) -> Result<PoolingKind> {
    if let Ok(model) = sec.get_object_as::<Model>(key) {
        return pooling_kind_from_model(model);
    }
    if let Ok(kind) = sec.get_object_as::<PoolingKind>(key) {
        return Ok(*kind);
    }
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(PoolingKind::ReduceMean),
        Some(ConfigValue::String(name)) => match name.as_str() {
            "reduce_mean" | "spacy-transformers.reduce_mean.v1" | "reduce_mean.v1" => {
                Ok(PoolingKind::ReduceMean)
            }
            "reduce_max" | "spacy-transformers.reduce_max.v1" | "reduce_max.v1" => {
                Ok(PoolingKind::ReduceMax)
            }
            "reduce_last" | "spacy-transformers.reduce_last.v1" | "reduce_last.v1" => {
                Ok(PoolingKind::ReduceLast)
            }
            "reduce_first" | "spacy-transformers.reduce_first.v1" | "reduce_first.v1" => {
                Ok(PoolingKind::ReduceFirst)
            }
            other => Err(SpacyError::Config(format!(
                "unsupported pooling name '{other}'"
            ))),
        },
        Some(other) => Err(SpacyError::Config(format!(
            "expected pooling layer for '{key}', got {other:?}"
        ))),
    }
}

fn extract_span_getter_arg(sec: &ResolvedSection, key: &str) -> Result<SpanGetter> {
    if let Ok(getter) = sec.get_object_as::<SpanGetter>(key) {
        return Ok(getter.clone());
    }
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => SpanGetter::strided(128, 96),
        Some(other) => Err(SpacyError::Config(format!(
            "expected resolved SpanGetter for '{key}', got {other:?}"
        ))),
    }
}

fn parse_curated_encoder_spec(
    arch: EncoderArchitecture,
    sec: &ResolvedSection,
) -> Result<CuratedEncoderSpec> {
    let vocab_size = req_usize(sec, "vocab_size")?;
    let default_eps = if arch.is_roberta_family() {
        1e-5
    } else {
        1e-12
    };
    let default_max_pos = if arch.is_roberta_family() { 514 } else { 512 };
    let default_pad = usize::from(arch.is_roberta_family());
    let default_types = if arch.is_roberta_family() { 1 } else { 2 };
    let default_drop = if arch.is_albert() { 0.0 } else { 0.1 };
    let default_act = if arch.is_albert() { "gelu_new" } else { "gelu" };

    let hidden_size = opt_usize(sec, "hidden_width", 768)?;
    let embedding_size = if arch.is_albert() {
        opt_usize(sec, "embedding_width", 128)?
    } else {
        hidden_size
    };
    let intermediate_size = opt_usize(sec, "intermediate_width", 3072)?;
    let num_attention_heads = opt_usize(sec, "num_attention_heads", 12)?;
    let num_hidden_layers = opt_usize(sec, "num_hidden_layers", 12)?;
    let num_hidden_groups = opt_usize(sec, "num_hidden_groups", 1)?;
    let inner_group_num = opt_usize(sec, "inner_group_num", 1)?;
    let max_position_embeddings = opt_usize(sec, "max_position_embeddings", default_max_pos)?;
    let model_max_length = opt_usize(sec, "model_max_length", 512)?;
    let pad_token_id = opt_usize(sec, "padding_idx", default_pad)?;
    let type_vocab_size = opt_usize(sec, "type_vocab_size", default_types)?;
    let layer_norm_eps = opt_f64(sec, "layer_norm_eps", default_eps)?;
    let hidden_dropout_prob = opt_f64(sec, "hidden_dropout_prob", default_drop)?;
    let attention_probs_dropout_prob = opt_f64(sec, "attention_probs_dropout_prob", default_drop)?;
    let hidden_act_str = opt_string(sec, "hidden_act", default_act)?;
    let hidden_act = EncoderActivation::from_name(&hidden_act_str)?;

    let config = EncoderConfig {
        architecture: arch,
        vocab_size,
        embedding_size,
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        intermediate_size,
        max_position_embeddings,
        model_max_length,
        type_vocab_size,
        layer_norm_eps,
        hidden_dropout_prob,
        attention_probs_dropout_prob,
        hidden_act,
        pad_token_id,
        num_hidden_groups,
        inner_group_num,
        has_pooler: false,
    };
    config.validate()?;

    let with_spans = match sec.get_object_as::<WithStridedSpansSpec>("with_spans") {
        Ok(ws) => *ws,
        Err(_) => WithStridedSpansSpec::default(),
    };

    let piece_encoder = match sec.get_object_as::<PieceEncoderSpec>("piece_encoder") {
        Ok(pe) => pe.clone(),
        Err(_) => PieceEncoderSpec {
            kind: PieceEncoderKind::Wordpiece,
            vocab_path: None,
            merges_path: None,
        },
    };

    let model_dir = opt_string_opt(sec, "model_dir")?.map(PathBuf::from);
    let seed = opt_u64(sec, "seed", 0)?;

    Ok(CuratedEncoderSpec {
        architecture: arch,
        config,
        with_spans,
        piece_encoder,
        model_dir,
        seed,
    })
}

fn build_tokenizer_from_piece_spec(
    spec: &PieceEncoderSpec,
    model_dir: Option<&Path>,
) -> Result<SubwordTokenizer> {
    if let Some(dir) = model_dir {
        let tok_json = dir.join("tokenizer.json");
        if tok_json.is_file() {
            return SubwordTokenizer::from_file(&tok_json);
        }
    }
    match (&spec.kind, &spec.vocab_path) {
        (PieceEncoderKind::BertWordpiece { .. } | PieceEncoderKind::Wordpiece, Some(p)) => {
            SubwordTokenizer::from_wordpiece_vocab_file(p, "[UNK]")
        }
        (PieceEncoderKind::ByteBpe, Some(vocab_p)) => {
            let merges_p = spec.merges_path.as_ref().ok_or_else(|| {
                SpacyError::Config(String::from(
                    "ByteBpeEncoder requires 'merges_path' alongside 'vocab_path'",
                ))
            })?;
            SubwordTokenizer::from_byte_bpe_files(vocab_p, merges_p, None)
        }
        (PieceEncoderKind::Sentencepiece, Some(p)) => {
            SubwordTokenizer::from_sentencepiece_model_file(p, SentencePieceAdapter::None)
        }
        (PieceEncoderKind::XlmrSentencepiece, Some(p)) => {
            SubwordTokenizer::from_sentencepiece_model_file(p, SentencePieceAdapter::XlmrFairseq)
        }
        (PieceEncoderKind::CamembertSentencepiece, Some(p)) => {
            SubwordTokenizer::from_sentencepiece_model_file(
                p,
                SentencePieceAdapter::CamembertFairseq,
            )
        }
        (_, None) => crate::pipeline::transformer::default_offline_wordpiece_tokenizer(),
    }
}

fn build_backbone_and_tokenizer_from_trf_spec(
    spec: &TransformerModelSpec,
) -> Result<(SubwordTokenizer, EncoderBackbone)> {
    let candidate = Path::new(&spec.name);
    if candidate.is_dir() {
        let backbone = EncoderLoader::from_local_dir(candidate, TrfDevice::Cpu)?;
        let tok_path = candidate.join("tokenizer.json");
        let tokenizer = if tok_path.is_file() {
            SubwordTokenizer::from_file(&tok_path)?
        } else {
            return Err(SpacyError::Serialization {
                format: "json",
                message: format!(
                    "local transformer directory '{}' is missing 'tokenizer.json'",
                    candidate.display()
                ),
            });
        };
        return Ok((tokenizer, backbone));
    }

    // Reject explicit path-like non-existent local directories instead of silently falling back.
    if spec.name.starts_with('/') || spec.name.starts_with("./") || spec.name.starts_with("../") {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("local transformer directory '{}' does not exist", spec.name),
        )));
    }

    let cfg = if let Some(explicit) = &spec.encoder_config {
        explicit.clone()
    } else {
        encoder_config_from_transformer_config(&spec.name, &spec.transformer_config)?
    };
    let backbone = EncoderLoader::from_config_random(cfg, spec.seed, TrfDevice::Cpu)?;
    let tokenizer = crate::pipeline::transformer::default_offline_wordpiece_tokenizer()?;
    Ok((tokenizer, backbone))
}

fn encoder_config_from_transformer_config(
    name: &str,
    trf_cfg: &ConfigSection,
) -> Result<EncoderConfig> {
    let arch = if let Some(ConfigValue::String(mt)) = trf_cfg.get("model_type") {
        EncoderArchitecture::from_model_type(mt)?
    } else {
        let lower = name.to_ascii_lowercase();
        if lower.contains("xlm") {
            EncoderArchitecture::XlmRoberta
        } else if lower.contains("camembert") {
            EncoderArchitecture::Camembert
        } else if lower.contains("roberta") {
            EncoderArchitecture::Roberta
        } else if lower.contains("albert") {
            EncoderArchitecture::Albert
        } else {
            EncoderArchitecture::Bert
        }
    };

    let get_u = |k: &str, default: usize| -> Result<usize> {
        match trf_cfg.get(k) {
            None | Some(ConfigValue::Null) => Ok(default),
            Some(ConfigValue::Int(i)) if *i >= 0 => Ok(*i as usize),
            Some(other) => Err(SpacyError::Config(format!(
                "transformer_config['{k}'] expected non-negative integer, got {other:?}"
            ))),
        }
    };

    let vocab_size = get_u("vocab_size", 64)?;
    let hidden_size = get_u("hidden_size", 16)?;
    let num_hidden_layers = get_u("num_hidden_layers", 2)?;
    let num_attention_heads = get_u("num_attention_heads", 2)?;
    let intermediate_size = get_u("intermediate_size", hidden_size * 2)?;

    let mut cfg = match arch {
        EncoderArchitecture::Bert => EncoderConfig::bert(
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
        ),
        EncoderArchitecture::Roberta
        | EncoderArchitecture::XlmRoberta
        | EncoderArchitecture::Camembert => EncoderConfig::roberta_family(
            arch,
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            intermediate_size,
        ),
        EncoderArchitecture::Albert => {
            let emb = get_u("embedding_size", hidden_size.clamp(2, 8))?;
            let mut c = EncoderConfig::albert(
                vocab_size,
                emb,
                hidden_size,
                num_hidden_layers,
                num_attention_heads,
                intermediate_size,
            );
            c.num_hidden_groups = get_u("num_hidden_groups", 1)?;
            c.inner_group_num = get_u("inner_group_num", 1)?;
            c
        }
    };
    cfg.max_position_embeddings = get_u("max_position_embeddings", 64)?;
    cfg.model_max_length = get_u("model_max_length", 60)?;
    cfg.validate()?;
    Ok(cfg)
}

/// Build the `spacy-curated-transformers.gradual_transformer_unfreezing.v1` [`BeforeUpdateCallback`].
pub fn create_gradual_transformer_unfreezing(
    target_pipes: BTreeMap<String, usize>,
) -> Result<BeforeUpdateCallback> {
    if target_pipes.is_empty() {
        return Err(SpacyError::Config(String::from(
            "gradual_transformer_unfreezing requires a non-empty target_pipes mapping",
        )));
    }
    if target_pipes.contains_key("*") && target_pipes.len() > 1 {
        return Err(SpacyError::Config(String::from(
            "gradual_transformer_unfreezing target_pipes cannot mix wildcard '*' with individual pipe names",
        )));
    }
    Ok(BeforeUpdateCallback::new(
        move |nlp: &mut Language, _epoch: usize, step: usize| {
            let all_names: Vec<String> = nlp
                .component_names()
                .into_iter()
                .map(str::to_string)
                .collect();
            if let Some(&unfreeze_step) = target_pipes.get("*") {
                for name in all_names {
                    let pipe = nlp.get_pipe_mut(&name)?;
                    if let Some(ctrf) = pipe.as_any_mut().downcast_mut::<CuratedTransformer>() {
                        ctrf.set_frozen(step < unfreeze_step);
                    } else if let Some(trf) = pipe.as_any_mut().downcast_mut::<Transformer>() {
                        trf.set_frozen(step < unfreeze_step);
                    }
                }
            } else {
                for (name, &unfreeze_step) in &target_pipes {
                    let pipe = nlp.get_pipe_mut(name)?;
                    if let Some(ctrf) = pipe.as_any_mut().downcast_mut::<CuratedTransformer>() {
                        ctrf.set_frozen(step < unfreeze_step);
                    } else if let Some(trf) = pipe.as_any_mut().downcast_mut::<Transformer>() {
                        trf.set_frozen(step < unfreeze_step);
                    } else {
                        return Err(SpacyError::Config(format!(
                            "gradual_transformer_unfreezing target '{name}' is not a Transformer or CuratedTransformer component"
                        )));
                    }
                }
            }
            Ok(())
        },
    ))
}

fn apply_model_loader_to_encoder(
    loader: &ModelLoaderSpec,
    current_cfg: &EncoderConfig,
    device: TrfDevice,
) -> Result<Option<EncoderBackbone>> {
    match loader {
        ModelLoaderSpec::HfEncoder { name, revision: _ } => {
            let p = Path::new(name);
            if p.is_dir() {
                return Ok(Some(EncoderLoader::from_local_dir(p, device)?));
            }
            #[cfg(feature = "hub")]
            {
                Ok(Some(EncoderLoader::from_hf_hub(
                    name,
                    loader.revision_str(),
                    device,
                )?))
            }
            #[cfg(not(feature = "hub"))]
            {
                Err(SpacyError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "HFTransformerEncoderLoader local directory '{}' not found (enable the 'hub' feature for remote downloads)",
                        p.display()
                    ),
                )))
            }
        }
        ModelLoaderSpec::SafeTensorsCheckpoint { path } => Ok(Some(
            EncoderLoader::from_config_and_file(current_cfg.clone(), path, device)?,
        )),
        _ => Ok(None),
    }
}

fn apply_model_loader_to_tokenizer(loader: &ModelLoaderSpec) -> Result<Option<SubwordTokenizer>> {
    match loader {
        ModelLoaderSpec::HfPieceEncoder { name, revision: _ } => {
            let p = Path::new(name);
            if p.is_file() {
                return Ok(Some(SubwordTokenizer::from_file(p)?));
            }
            if p.is_dir() {
                let tok_file = p.join("tokenizer.json");
                return Ok(Some(SubwordTokenizer::from_file(&tok_file)?));
            }
            #[cfg(feature = "hub")]
            {
                let client = crate::backend::HfHubClient::new();
                let downloaded = client.get_model_file_with_revision(
                    name,
                    "tokenizer.json",
                    loader.revision_str(),
                )?;
                Ok(Some(SubwordTokenizer::from_file(&downloaded)?))
            }
            #[cfg(not(feature = "hub"))]
            {
                Err(SpacyError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "HFPieceEncoderLoader local path '{}' not found (enable the 'hub' feature for remote downloads)",
                        p.display()
                    ),
                )))
            }
        }
        ModelLoaderSpec::Wordpiece { path } => Ok(Some(
            SubwordTokenizer::from_wordpiece_vocab_file(path, "[UNK]")?,
        )),
        ModelLoaderSpec::ByteBpe {
            vocab_path,
            merges_path,
        } => Ok(Some(SubwordTokenizer::from_byte_bpe_files(
            vocab_path,
            merges_path,
            None,
        )?)),
        ModelLoaderSpec::Sentencepiece { path, adapter } => Ok(Some(
            SubwordTokenizer::from_sentencepiece_model_file(path, *adapter)?,
        )),
        _ => Ok(None),
    }
}

impl ModelLoaderSpec {
    #[cfg(feature = "hub")]
    fn revision_str(&self) -> Option<&str> {
        match self {
            Self::HfEncoder { revision, .. } | Self::HfPieceEncoder { revision, .. } => {
                revision.as_deref()
            }
            _ => None,
        }
    }
}

fn resolve_loader_spec_from_value(
    key: &str,
    val: &ConfigValue,
    hub: &RegistryHub,
) -> Result<ModelLoaderSpec> {
    let ConfigValue::Section(sec) = val else {
        return Err(SpacyError::Config(format!(
            "[initialize.components] '{key}' expected a @model_loaders section, got {val:?}"
        )));
    };
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("loader", ConfigValue::Section(sec.clone()));
    let resolved = cfg.resolve(hub)?;
    let spec = resolved.get_object_as::<ModelLoaderSpec>("loader")?;
    Ok(spec.clone())
}

// ---------------------------------------------------------------------------
// 1. FactoryRegistry registration
// ---------------------------------------------------------------------------

/// Register `"transformer"`, `"curated_transformer"`, `"hf_text_pipe"`, and `"hf_token_pipe"`
/// pipeline factories into `registry`.
///
/// Duplicate registrations fail immediately with [`SpacyError::Registry`].
#[allow(clippy::too_many_lines)]
pub fn register_transformers_factories(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory(
        "transformer",
        transformer_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let max_batch_items = match ctx.pipe_cfg().get("max_batch_items") {
                None | Some(ConfigValue::Null) => DEFAULT_MAX_BATCH_ITEMS,
                Some(ConfigValue::Int(i)) if *i > 0 => *i as usize,
                Some(ConfigValue::Int(i)) => {
                    return Err(SpacyError::InvalidInput(format!(
                        "Transformer max_batch_items must be > 0, got {i}"
                    )));
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected positive integer for transformer 'max_batch_items', got {other:?}"
                    )));
                }
            };
            let frozen = match ctx.pipe_cfg().get("frozen") {
                None | Some(ConfigValue::Null) => false,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected bool for transformer 'frozen', got {other:?}"
                    )));
                }
            };

            let annotation_setter = if let Some(ConfigValue::Section(setter_sec)) =
                ctx.pipe_cfg().get("set_extra_annotations")
            {
                let hub = ctx.registry_hub().ok_or_else(|| {
                    SpacyError::Config(String::from(
                        "resolving transformer 'set_extra_annotations' requires a RegistryHub",
                    ))
                })?;
                let mut tmp = Config::new();
                tmp.root_mut()
                    .insert("setter", ConfigValue::Section(setter_sec.clone()));
                let resolved = tmp.resolve(hub)?;
                resolved
                    .get_object_as::<AnnotationSetter>("setter")?
                    .clone()
            } else {
                AnnotationSetter::Null
            };

            let trf = if let Some(ConfigValue::Section(model_sec)) = ctx.pipe_cfg().get("model")
                && model_sec.contains_key("@architectures")
            {
                let hub = ctx.registry_hub().ok_or_else(|| {
                    SpacyError::Config(String::from(
                        "resolving transformer 'model' requires a RegistryHub",
                    ))
                })?;
                let mut tmp = Config::new();
                tmp.root_mut()
                    .insert("model", ConfigValue::Section(model_sec.clone()));
                let resolved = tmp.resolve(hub)?;
                let spec = resolved.get_object_as::<TransformerModelSpec>("model")?;
                let (tokenizer, backbone) = build_backbone_and_tokenizer_from_trf_spec(spec)?;
                Transformer::new(
                    Arc::clone(ctx.vocab()),
                    tokenizer,
                    backbone,
                    spec.get_spans.clone(),
                    ctx.name(),
                )?
                .with_max_batch_items(max_batch_items)?
                .with_annotation_setter(annotation_setter)
                .with_frozen(frozen)
                .with_cfg(ctx.pipe_cfg().clone())
            } else {
                build_default_offline_transformer(
                    Arc::clone(ctx.vocab()),
                    ctx.name(),
                    0,
                    TrfDevice::Cpu,
                )?
                .with_max_batch_items(max_batch_items)?
                .with_annotation_setter(annotation_setter)
                .with_frozen(frozen)
                .with_cfg(ctx.pipe_cfg().clone())
            };
            Ok(Box::new(trf))
        },
    )?;

    registry.register_factory(
        "curated_transformer",
        curated_transformer_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let frozen = match ctx.pipe_cfg().get("frozen") {
                None | Some(ConfigValue::Null) => false,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected bool for curated_transformer 'frozen', got {other:?}"
                    )));
                }
            };
            let all_layer_outputs = match ctx.pipe_cfg().get("all_layer_outputs") {
                None | Some(ConfigValue::Null) => false,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected bool for curated_transformer 'all_layer_outputs', got {other:?}"
                    )));
                }
            };

            let ctrf = if let Some(ConfigValue::Section(model_sec)) = ctx.pipe_cfg().get("model")
                && model_sec.contains_key("@architectures")
            {
                let hub = ctx.registry_hub().ok_or_else(|| {
                    SpacyError::Config(String::from(
                        "resolving curated_transformer 'model' requires a RegistryHub",
                    ))
                })?;
                let mut tmp = Config::new();
                tmp.root_mut()
                    .insert("model", ConfigValue::Section(model_sec.clone()));
                let resolved = tmp.resolve(hub)?;
                let spec = resolved.get_object_as::<CuratedEncoderSpec>("model")?;
                let backbone = match &spec.model_dir {
                    Some(dir) => EncoderLoader::from_local_dir(dir, TrfDevice::Cpu)?,
                    None => EncoderLoader::from_config_random(
                        spec.config.clone(),
                        spec.seed,
                        TrfDevice::Cpu,
                    )?,
                };
                let tokenizer = build_tokenizer_from_piece_spec(
                    &spec.piece_encoder,
                    spec.model_dir.as_deref(),
                )?;
                CuratedTransformer::new(Arc::clone(ctx.vocab()), tokenizer, backbone, ctx.name())?
                    .with_strided_spans(
                        spec.with_spans.window,
                        spec.with_spans.stride,
                        spec.with_spans.batch_size,
                    )?
                    .with_all_layer_outputs(all_layer_outputs)
                    .with_frozen(frozen)
                    .with_cfg(ctx.pipe_cfg().clone())
            } else {
                build_default_offline_curated_transformer(
                    Arc::clone(ctx.vocab()),
                    ctx.name(),
                    0,
                    TrfDevice::Cpu,
                )?
                .with_all_layer_outputs(all_layer_outputs)
                .with_frozen(frozen)
                .with_cfg(ctx.pipe_cfg().clone())
            };
            Ok(Box::new(ctrf))
        },
    )?;

    registry.register_factory(
        "hf_text_pipe",
        hf_text_pipe_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let model_str = match ctx.pipe_cfg().get("model") {
                Some(ConfigValue::String(s)) if !s.trim().is_empty() => s.clone(),
                None | Some(ConfigValue::Null) | Some(ConfigValue::String(_)) => {
                    return Err(SpacyError::Config(String::from(
                        "No model provided for hf_text_pipe. Specify a local model directory (or Hub repo with feature 'hub') in config['model']",
                    )));
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-empty string for hf_text_pipe 'model', got {other:?}"
                    )));
                }
            };
            let revision = match ctx.pipe_cfg().get("revision") {
                None | Some(ConfigValue::Null) => String::from(DEFAULT_HF_REVISION),
                Some(ConfigValue::String(s)) if !s.trim().is_empty() => s.clone(),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-empty string for hf_text_pipe 'revision', got {other:?}"
                    )));
                }
            };
            let stride = match ctx.pipe_cfg().get("stride") {
                None | Some(ConfigValue::Null) => None,
                Some(ConfigValue::Int(v)) if *v >= 0 => Some(*v as usize),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-negative integer or null for hf_text_pipe 'stride', got {other:?}"
                    )));
                }
            };
            let max_length = match ctx.pipe_cfg().get("max_length") {
                None | Some(ConfigValue::Null) => None,
                Some(ConfigValue::Int(v)) if *v > 0 => Some(*v as usize),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected positive integer or null for hf_text_pipe 'max_length', got {other:?}"
                    )));
                }
            };
            let truncation = match ctx.pipe_cfg().get("truncation") {
                None | Some(ConfigValue::Null) => TruncationPolicy::TruncateRight,
                Some(ConfigValue::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "truncate_right" | "true" => TruncationPolicy::TruncateRight,
                    "error" | "false" => TruncationPolicy::Error,
                    other => {
                        return Err(SpacyError::Config(format!(
                            "unsupported hf_text_pipe truncation '{other}' (expected truncate_right or error)"
                        )));
                    }
                },
                Some(ConfigValue::Bool(b)) => {
                    if *b {
                        TruncationPolicy::TruncateRight
                    } else {
                        TruncationPolicy::Error
                    }
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string or bool for hf_text_pipe 'truncation', got {other:?}"
                    )));
                }
            };
            let annotate = match ctx.pipe_cfg().get("annotate") {
                None | Some(ConfigValue::Null) => TextCatAnnotate::Cats,
                Some(ConfigValue::String(s)) => TextCatAnnotate::from_config_str(s)?,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string for hf_text_pipe 'annotate', got {other:?}"
                    )));
                }
            };
            let score_mode = match ctx.pipe_cfg().get("score_mode") {
                None | Some(ConfigValue::Null) => ScoreMode::Auto,
                Some(ConfigValue::String(s)) => ScoreMode::from_config_str(s)?,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string for hf_text_pipe 'score_mode', got {other:?}"
                    )));
                }
            };

            let pipe = load_hf_text_pipe_from_source(
                Arc::clone(ctx.vocab()),
                &model_str,
                &revision,
                ctx.name(),
                TrfDevice::Cpu,
            )?
            .with_revision(revision)
            .with_max_length(max_length)?
            .with_stride(stride)?
            .with_truncation(truncation)
            .with_annotate(annotate)?
            .with_score_mode(score_mode)
            .with_cfg(ctx.pipe_cfg().clone());

            Ok(Box::new(pipe))
        },
    )?;

    registry.register_factory(
        "hf_token_pipe",
        hf_token_pipe_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let model_str = match ctx.pipe_cfg().get("model") {
                Some(ConfigValue::String(s)) if !s.trim().is_empty() => s.clone(),
                None | Some(ConfigValue::Null) | Some(ConfigValue::String(_)) => {
                    return Err(SpacyError::Config(String::from(
                        "No model provided for hf_token_pipe. Specify a local model directory (or Hub repo with feature 'hub') in config['model']",
                    )));
                }
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-empty string for hf_token_pipe 'model', got {other:?}"
                    )));
                }
            };
            let revision = match ctx.pipe_cfg().get("revision") {
                None | Some(ConfigValue::Null) => String::from(DEFAULT_HF_REVISION),
                Some(ConfigValue::String(s)) if !s.trim().is_empty() => s.clone(),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-empty string for hf_token_pipe 'revision', got {other:?}"
                    )));
                }
            };
            let stride = match ctx.pipe_cfg().get("stride") {
                None => Some(DEFAULT_TOKEN_STRIDE),
                Some(ConfigValue::Null) => None,
                Some(ConfigValue::Int(v)) if *v >= 0 => Some(*v as usize),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected non-negative integer or null for hf_token_pipe 'stride', got {other:?}"
                    )));
                }
            };
            let aggregation_strategy = match ctx.pipe_cfg().get("aggregation_strategy") {
                None | Some(ConfigValue::Null) => AggregationStrategy::Average,
                Some(ConfigValue::String(s)) => s.parse::<AggregationStrategy>()?,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string for hf_token_pipe 'aggregation_strategy', got {other:?}"
                    )));
                }
            };
            let annotate_str = match ctx.pipe_cfg().get("annotate") {
                None | Some(ConfigValue::Null) => "ents",
                Some(ConfigValue::String(s)) => s.as_str(),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string for hf_token_pipe 'annotate', got {other:?}"
                    )));
                }
            };
            let spans_key = match ctx.pipe_cfg().get("annotate_spans_key") {
                None | Some(ConfigValue::Null) => None,
                Some(ConfigValue::String(s)) => Some(s.as_str()),
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string or null for hf_token_pipe 'annotate_spans_key', got {other:?}"
                    )));
                }
            };
            let annotate = TokenCatAnnotate::from_config(annotate_str, spans_key)?;
            let alignment_mode = match ctx.pipe_cfg().get("alignment_mode") {
                None | Some(ConfigValue::Null) => spacy_core::tokens::doc::AlignmentMode::Strict,
                Some(ConfigValue::String(s)) => parse_alignment_mode(s)?,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected string for hf_token_pipe 'alignment_mode', got {other:?}"
                    )));
                }
            };
            let overwrite_ents = match ctx.pipe_cfg().get("overwrite_ents") {
                None | Some(ConfigValue::Null) => true,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(SpacyError::Config(format!(
                        "expected bool for hf_token_pipe 'overwrite_ents', got {other:?}"
                    )));
                }
            };

            let pipe = load_hf_token_pipe_from_source(
                Arc::clone(ctx.vocab()),
                &model_str,
                &revision,
                ctx.name(),
                TrfDevice::Cpu,
            )?;
            let eff_stride = match stride {
                Some(s) if s < pipe.model().encoder_config().model_max_length => Some(s),
                Some(s) if ctx.pipe_cfg().contains_key("stride") => {
                    return Err(SpacyError::Config(format!(
                        "hf_token_pipe stride ({s}) must be strictly smaller than model_max_length ({})",
                        pipe.model().encoder_config().model_max_length
                    )));
                }
                _ => None,
            };
            let pipe = pipe
                .with_revision(revision)
                .with_stride(eff_stride)?
                .with_aggregation_strategy(aggregation_strategy)
                .with_annotate(annotate)?
                .with_alignment_mode(alignment_mode)
                .with_overwrite_ents(overwrite_ents)
                .with_cfg(ctx.pipe_cfg().clone());

            Ok(Box::new(pipe))
        },
    )?;

    Ok(())
}

fn is_explicit_local_path(spec: &str) -> bool {
    spec.starts_with('/')
        || spec.starts_with("./")
        || spec.starts_with("../")
        || Path::new(spec).is_absolute()
}

fn load_hf_text_pipe_from_source(
    vocab: Arc<spacy_core::vocab::Vocab>,
    model_str: &str,
    #[cfg_attr(not(feature = "hub"), allow(unused_variables))] revision: &str,
    name: &str,
    device: TrfDevice,
) -> Result<HFTextClassificationPipe> {
    let candidate = Path::new(model_str);
    if candidate.is_dir() {
        return HFTextClassificationPipe::from_local_dir(vocab, candidate, name, device);
    }
    if is_explicit_local_path(model_str) {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("local hf_text_pipe model directory '{model_str}' does not exist"),
        )));
    }
    #[cfg(feature = "hub")]
    {
        HFTextClassificationPipe::from_hf_hub(vocab, model_str, Some(revision), name, device)
    }
    #[cfg(not(feature = "hub"))]
    {
        Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "local hf_text_pipe model directory '{model_str}' not found (enable the 'hub' feature for remote Hugging Face Hub downloads)"
            ),
        )))
    }
}

fn load_hf_token_pipe_from_source(
    vocab: Arc<spacy_core::vocab::Vocab>,
    model_str: &str,
    #[cfg_attr(not(feature = "hub"), allow(unused_variables))] revision: &str,
    name: &str,
    device: TrfDevice,
) -> Result<HFTokenClassificationPipe> {
    let candidate = Path::new(model_str);
    if candidate.is_dir() {
        return HFTokenClassificationPipe::from_local_dir(vocab, candidate, name, device);
    }
    if is_explicit_local_path(model_str) {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("local hf_token_pipe model directory '{model_str}' does not exist"),
        )));
    }
    #[cfg(feature = "hub")]
    {
        HFTokenClassificationPipe::from_hf_hub(vocab, model_str, Some(revision), name, device)
    }
    #[cfg(not(feature = "hub"))]
    {
        Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "local hf_token_pipe model directory '{model_str}' not found (enable the 'hub' feature for remote Hugging Face Hub downloads)"
            ),
        )))
    }
}

/// Build a [`FactoryRegistry`] combining all 21 built-in spaCy factories with `"transformer"`,
/// `"curated_transformer"`, `"hf_text_pipe"`, and `"hf_token_pipe"`.
pub fn transformers_factory_registry() -> Result<FactoryRegistry> {
    let mut reg = spacy_ml::builtin_factory_registry()?;
    register_transformers_factories(&mut reg)?;
    Ok(reg)
}

// ---------------------------------------------------------------------------
// 2. RegistryHub registration
// ---------------------------------------------------------------------------

/// Register all `spacy-transformers` and `spacy-curated-transformers` factories into `hub`.
///
/// Registers:
/// - `"misc"` & `"span_getters"`: `doc_spans.v1`, `sent_spans.v1`, `strided_spans.v1`
/// - `"layers"`: pooling 4종 + `ScalarWeight.v1`
/// - `"architectures"`: `spacy-transformers` 7종 + `spacy-curated-transformers` 5 encoders +
///   `WithStridedSpans.v1` + `ScalarWeight.v1` + 3 canonical listeners & 2 aliases + 6 piece encoders
/// - `"annotation_setters"` & `"misc"`: `spacy-transformers.null_annotation_setter.v1`
/// - `"callbacks"`: `spacy-curated-transformers.gradual_transformer_unfreezing.v1`
/// - `"model_loaders"`: 6 curated loader factories (rejecting pickle `.bin` files)
#[allow(clippy::too_many_lines)]
pub fn register_transformers_registries(hub: &mut RegistryHub) -> Result<()> {
    // 1. Span getters in both "misc" and "span_getters"
    for ns in ["misc", "span_getters"] {
        hub.register(ns, DOC_SPANS_FACTORY, |_sec| {
            Ok(Box::new(SpanGetter::DocSpans))
        })?;
        hub.register(ns, SENT_SPANS_FACTORY, |_sec| {
            Ok(Box::new(SpanGetter::SentSpans))
        })?;
        hub.register(ns, STRIDED_SPANS_FACTORY, |sec| {
            let window = opt_usize(&sec, "window", 128)?;
            let stride = opt_usize(&sec, "stride", 96)?;
            let getter = SpanGetter::strided(window, stride)?;
            Ok(Box::new(getter))
        })?;
    }

    // 2. Pooling + ScalarWeight in "layers"
    for kind in [
        PoolingKind::ReduceMean,
        PoolingKind::ReduceMax,
        PoolingKind::ReduceLast,
        PoolingKind::ReduceFirst,
    ] {
        hub.register("layers", kind.factory_name(), move |_sec| {
            Ok(Box::new(build_pooling_model(kind)))
        })?;
    }

    hub.register("layers", SCALAR_WEIGHT_FACTORY, |sec| {
        let num_layers = req_usize(&sec, "num_layers")?;
        let dropout_prob = opt_f32(&sec, "dropout_prob", DEFAULT_SCALAR_WEIGHT_DROPOUT)?;
        let model = build_scalar_weight_model(num_layers, dropout_prob)?;
        Ok(Box::new(model))
    })?;

    // 3. Annotation setters in "annotation_setters" and "misc"
    for ns in ["annotation_setters", "misc"] {
        hub.register(ns, NULL_ANNOTATION_SETTER_FACTORY, |_sec| {
            Ok(Box::new(AnnotationSetter::Null))
        })?;
    }

    // 4. spacy-transformers @architectures (7)
    hub.register(
        "architectures",
        "spacy-transformers.TransformerListener.v1",
        |sec| {
            let pooling = extract_pooling_arg(&sec, "pooling")?;
            let grad_factor = opt_f32(&sec, "grad_factor", 1.0)?;
            let upstream = opt_string(&sec, "upstream", "*")?;
            let width = opt_usize_opt(&sec, "width")?;
            Ok(Box::new(build_transformer_listener_v1(
                pooling,
                grad_factor,
                upstream,
                width,
            )))
        },
    )?;

    for ver in ["v1", "v2", "v3"] {
        let trf_model_name = format!("spacy-transformers.TransformerModel.{ver}");
        hub.register("architectures", &trf_model_name, |sec| {
            let name = req_string(&sec, "name")?;
            let get_spans = extract_span_getter_arg(&sec, "get_spans")?;
            let tokenizer_config = opt_section(&sec, "tokenizer_config")?;
            let transformer_config = opt_section(&sec, "transformer_config")?;
            let mixed_precision = opt_bool(&sec, "mixed_precision", false)?;
            let grad_scaler_config = opt_section(&sec, "grad_scaler_config")?;
            let seed = opt_u64(&sec, "seed", 0)?;
            Ok(Box::new(TransformerModelSpec {
                name,
                get_spans,
                tokenizer_config,
                transformer_config,
                mixed_precision,
                grad_scaler_config,
                encoder_config: None,
                seed,
            }))
        })?;

        let tok2vec_trf_name = format!("spacy-transformers.Tok2VecTransformer.{ver}");
        hub.register("architectures", &tok2vec_trf_name, |sec| {
            let name = req_string(&sec, "name")?;
            let get_spans = extract_span_getter_arg(&sec, "get_spans")?;
            let tokenizer_config = opt_section(&sec, "tokenizer_config")?;
            let transformer_config = opt_section(&sec, "transformer_config")?;
            let pooling = extract_pooling_arg(&sec, "pooling")?;
            let grad_factor = opt_f32(&sec, "grad_factor", 1.0)?;
            let mixed_precision = opt_bool(&sec, "mixed_precision", false)?;
            let grad_scaler_config = opt_section(&sec, "grad_scaler_config")?;
            let seed = opt_u64(&sec, "seed", 0)?;
            let spec = TransformerModelSpec {
                name,
                get_spans: get_spans.clone(),
                tokenizer_config,
                transformer_config,
                mixed_precision,
                grad_scaler_config,
                encoder_config: None,
                seed,
            };
            let (tokenizer, backbone) = build_backbone_and_tokenizer_from_trf_spec(&spec)?;
            Ok(Box::new(build_tok2vec_transformer(
                tokenizer,
                backbone,
                get_spans,
                pooling,
                grad_factor,
            )))
        })?;
    }

    // 5. spacy-curated-transformers @architectures: 5 encoders
    for (name, arch) in [
        (
            "spacy-curated-transformers.AlbertTransformer.v1",
            EncoderArchitecture::Albert,
        ),
        (
            "spacy-curated-transformers.BertTransformer.v1",
            EncoderArchitecture::Bert,
        ),
        (
            "spacy-curated-transformers.CamembertTransformer.v1",
            EncoderArchitecture::Camembert,
        ),
        (
            "spacy-curated-transformers.RobertaTransformer.v1",
            EncoderArchitecture::Roberta,
        ),
        (
            "spacy-curated-transformers.XlmrTransformer.v1",
            EncoderArchitecture::XlmRoberta,
        ),
    ] {
        hub.register("architectures", name, move |sec| {
            Ok(Box::new(parse_curated_encoder_spec(arch, &sec)?))
        })?;
    }

    // 6. WithStridedSpans.v1 & ScalarWeight.v1 in "architectures" (STOP-0 decision 2-B)
    hub.register(
        "architectures",
        "spacy-curated-transformers.WithStridedSpans.v1",
        |sec| {
            let window = opt_usize(&sec, "window", DEFAULT_CURATED_WINDOW)?;
            let stride = opt_usize(&sec, "stride", DEFAULT_CURATED_STRIDE)?;
            let batch_size = opt_usize(&sec, "batch_size", DEFAULT_CURATED_BATCH_SIZE)?;
            Ok(Box::new(WithStridedSpansSpec::new(
                window, stride, batch_size,
            )?))
        },
    )?;

    hub.register("architectures", SCALAR_WEIGHT_FACTORY, |sec| {
        let num_layers = req_usize(&sec, "num_layers")?;
        let dropout_prob = opt_f32(&sec, "dropout_prob", DEFAULT_SCALAR_WEIGHT_DROPOUT)?;
        // Upstream ScalarWeight.v1 takes hidden layer count and adds +1 for the embedding layer;
        // preserve explicit total count if `include_embedding = false`.
        let include_emb = opt_bool(&sec, "include_embedding", true)?;
        let total = if include_emb {
            num_layers + 1
        } else {
            num_layers
        };
        let model = build_scalar_weight_model(total, dropout_prob)?;
        Ok(Box::new(model))
    })?;

    // 7. Curated listeners: 3 canonical + 2 compatibility aliases (STOP-0 decision 2-B)
    for last_name in [
        "spacy-curated-transformers.LastTransformerLayerListener.v1",
        "spacy-curated-transformers.LastHiddenListener.v1",
    ] {
        hub.register("architectures", last_name, |sec| {
            let width = opt_usize_opt(&sec, "width")?;
            let pooling = extract_pooling_arg(&sec, "pooling")?;
            let upstream = opt_string(&sec, "upstream", "*")?;
            let grad_factor = opt_f32(&sec, "grad_factor", 1.0)?;
            Ok(Box::new(build_last_transformer_layer_listener_v1(
                width,
                pooling,
                upstream,
                grad_factor,
            )))
        })?;
    }

    for sw_listener_name in [
        "spacy-curated-transformers.ScalarWeightingListener.v1",
        "spacy-curated-transformers.ScalarWeightListener.v1",
    ] {
        hub.register("architectures", sw_listener_name, |sec| {
            let width = opt_usize_opt(&sec, "width")?;
            let pooling = extract_pooling_arg(&sec, "pooling")?;
            let upstream = opt_string(&sec, "upstream", "*")?;
            let grad_factor = opt_f32(&sec, "grad_factor", 1.0)?;
            let (num_layers, dropout_prob) =
                if let Ok(sw_model) = sec.get_object_as::<Model>("weighting") {
                    scalar_weight_spec_from_model(sw_model)?
                } else {
                    let nl = req_usize(&sec, "num_layers")?;
                    let dp = opt_f32(&sec, "dropout_prob", DEFAULT_SCALAR_WEIGHT_DROPOUT)?;
                    (nl, dp)
                };
            Ok(Box::new(build_scalar_weighting_listener_v1(
                width,
                num_layers,
                dropout_prob,
                pooling,
                upstream,
                grad_factor,
            )?))
        })?;
    }

    hub.register(
        "architectures",
        "spacy-curated-transformers.TransformerLayersListener.v1",
        |sec| {
            let layers = req_usize(&sec, "layers")?;
            let width = opt_usize_opt(&sec, "width")?;
            let pooling = extract_pooling_arg(&sec, "pooling")?;
            let upstream = opt_string(&sec, "upstream", "*")?;
            let grad_factor = opt_f32(&sec, "grad_factor", 1.0)?;
            Ok(Box::new(build_transformer_layers_listener_v1(
                layers,
                width,
                pooling,
                upstream,
                grad_factor,
            )?))
        },
    )?;

    // 8. Piece encoders (6) in "architectures" (STOP-0 decision 3-A)
    hub.register(
        "architectures",
        "spacy-curated-transformers.BertWordpieceEncoder.v1",
        |sec| {
            let lowercase = opt_bool(&sec, "lowercase", false)?;
            let vocab_path = opt_string_opt(&sec, "vocab_path")?.map(PathBuf::from);
            Ok(Box::new(PieceEncoderSpec {
                kind: PieceEncoderKind::BertWordpiece { lowercase },
                vocab_path,
                merges_path: None,
            }))
        },
    )?;
    for (name, kind) in [
        (
            "spacy-curated-transformers.WordpieceEncoder.v1",
            PieceEncoderKind::Wordpiece,
        ),
        (
            "spacy-curated-transformers.ByteBpeEncoder.v1",
            PieceEncoderKind::ByteBpe,
        ),
        (
            "spacy-curated-transformers.SentencepieceEncoder.v1",
            PieceEncoderKind::Sentencepiece,
        ),
        (
            "spacy-curated-transformers.XlmrSentencepieceEncoder.v1",
            PieceEncoderKind::XlmrSentencepiece,
        ),
        (
            "spacy-curated-transformers.CamembertSentencepieceEncoder.v1",
            PieceEncoderKind::CamembertSentencepiece,
        ),
    ] {
        hub.register("architectures", name, move |sec| {
            let vocab_path = opt_string_opt(&sec, "vocab_path")?.map(PathBuf::from);
            let merges_path = opt_string_opt(&sec, "merges_path")?.map(PathBuf::from);
            Ok(Box::new(PieceEncoderSpec {
                kind: kind.clone(),
                vocab_path,
                merges_path,
            }))
        })?;
    }

    // 9. @callbacks: gradual_transformer_unfreezing.v1 (STOP-0 decision 3-A)
    hub.register("callbacks", GRADUAL_UNFREEZING_CALLBACK, |sec| {
        let targets_sec = opt_section(&sec, "target_pipes")?;
        let mut map = BTreeMap::new();
        for (k, v) in targets_sec.entries() {
            match v {
                ConfigValue::Int(step) if *step >= 0 => {
                    map.insert(k.clone(), *step as usize);
                }
                other => {
                    return Err(SpacyError::Config(format!(
                        "gradual_transformer_unfreezing target_pipes['{k}'] expected non-negative integer, got {other:?}"
                    )));
                }
            }
        }
        Ok(Box::new(create_gradual_transformer_unfreezing(map)?))
    })?;

    // 10. @model_loaders (6, STOP-0 decision 3-A, rej:pickle-serialization)
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.HFTransformerEncoderLoader.v1",
        |sec| {
            let name = req_string(&sec, "name")?;
            let revision = opt_string_opt(&sec, "revision")?;
            Ok(Box::new(ModelLoaderSpec::HfEncoder { name, revision }))
        },
    )?;
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.HFPieceEncoderLoader.v1",
        |sec| {
            let name = req_string(&sec, "name")?;
            let revision = opt_string_opt(&sec, "revision")?;
            Ok(Box::new(ModelLoaderSpec::HfPieceEncoder { name, revision }))
        },
    )?;
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.WordpieceLoader.v1",
        |sec| {
            let path = PathBuf::from(req_string(&sec, "path")?);
            Ok(Box::new(ModelLoaderSpec::Wordpiece { path }))
        },
    )?;
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.ByteBpeLoader.v1",
        |sec| {
            let vocab_path = PathBuf::from(req_string(&sec, "vocab_path")?);
            let merges_path = PathBuf::from(req_string(&sec, "merges_path")?);
            Ok(Box::new(ModelLoaderSpec::ByteBpe {
                vocab_path,
                merges_path,
            }))
        },
    )?;
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.SentencepieceLoader.v1",
        |sec| {
            let path = PathBuf::from(req_string(&sec, "path")?);
            let adapter_str = opt_string(&sec, "adapter", "none")?;
            let adapter = match adapter_str.to_ascii_lowercase().as_str() {
                "none" | "" => SentencePieceAdapter::None,
                "xlmr" | "xlm-roberta" | "xlm_roberta" => SentencePieceAdapter::XlmrFairseq,
                "camembert" => SentencePieceAdapter::CamembertFairseq,
                other => {
                    return Err(SpacyError::Config(format!(
                        "unsupported SentencePiece adapter '{other}'"
                    )));
                }
            };
            Ok(Box::new(ModelLoaderSpec::Sentencepiece { path, adapter }))
        },
    )?;
    hub.register(
        "model_loaders",
        "spacy-curated-transformers.PyTorchCheckpointLoader.v1",
        |sec| {
            let path = PathBuf::from(req_string(&sec, "path")?);
            crate::encoders::loader::reject_pickle_extension(&path)?;
            Ok(Box::new(ModelLoaderSpec::SafeTensorsCheckpoint { path }))
        },
    )?;

    Ok(())
}

/// Build a [`RegistryHub`] combining all built-in `spacy-training` registries with every
/// `spacy-transformers` and `spacy-curated-transformers` registration.
pub fn transformers_registry_hub() -> Result<RegistryHub> {
    let mut hub = spacy_training::builtin_training_registry_hub()?;
    register_transformers_registries(&mut hub)?;
    Ok(hub)
}

// ---------------------------------------------------------------------------
// 3. TrainingDispatchRegistry registration
// ---------------------------------------------------------------------------

/// Register [`Transformer`] and [`CuratedTransformer`] training, scoring, two-stage upstream
/// batch hooks, automatic listener wiring, `[initialize.components.<name>]` loader hooks,
/// and evaluation-only scoring for [`HFTextClassificationPipe`] and [`HFTokenClassificationPipe`]
/// into `registry`.
pub fn register_transformers_dispatch(registry: &mut TrainingDispatchRegistry) {
    registry.register_trainable::<Transformer>();
    registry.register_trainable::<CuratedTransformer>();
    registry.register_scorable::<HFTextClassificationPipe>();
    registry.register_scorable::<HFTokenClassificationPipe>();

    registry.register_upstream_batch::<Transformer, _, _, _, _>(
        |pipe, examples, drop, seed| pipe.begin_batch(examples, drop, seed),
        |pipe, sgd, losses| pipe.finish_batch(sgd, losses),
        |pipe| pipe.clear_batch_state(),
        |_pipe| true,
    );
    registry.register_upstream_batch::<CuratedTransformer, _, _, _, _>(
        |pipe, examples, drop, seed| pipe.begin_batch(examples, drop, seed),
        |pipe, sgd, losses| pipe.finish_batch(sgd, losses),
        |pipe| pipe.clear_batch_state(),
        |_pipe| true,
    );

    registry.register_listener_connector(|nlp| {
        // DD:DQ-347 — Bind connected listener count explicitly instead of `let _ =`.
        let _connected = connect_transformer_listeners(nlp)?;
        Ok(())
    });

    registry.register_component_init_section::<Transformer, _>(|pipe, sec, hub| {
        for (key, val) in sec.entries() {
            if matches!(val, ConfigValue::Null) {
                continue;
            }
            match key.as_str() {
                "encoder_loader" => {
                    let spec = resolve_loader_spec_from_value(key, val, hub)?;
                    if let Some(backbone) = apply_model_loader_to_encoder(
                        &spec,
                        pipe.backbone().config(),
                        pipe.backbone().device(),
                    )? {
                        pipe.set_backbone(backbone);
                    }
                }
                "piecer_loader" | "tokenizer_loader" => {
                    let spec = resolve_loader_spec_from_value(key, val, hub)?;
                    if let Some(tok) = apply_model_loader_to_tokenizer(&spec)? {
                        pipe.set_tokenizer(tok);
                    }
                }
                unknown => {
                    return Err(SpacyError::Config(format!(
                        "unsupported setting '{unknown}' in [initialize.components] for Transformer"
                    )));
                }
            }
        }
        Ok(())
    });

    registry.register_component_init_section::<CuratedTransformer, _>(|pipe, sec, hub| {
        for (key, val) in sec.entries() {
            if matches!(val, ConfigValue::Null) {
                continue;
            }
            match key.as_str() {
                "encoder_loader" => {
                    let spec = resolve_loader_spec_from_value(key, val, hub)?;
                    if let Some(backbone) = apply_model_loader_to_encoder(
                        &spec,
                        pipe.backbone().config(),
                        pipe.backbone().device(),
                    )? {
                        pipe.set_backbone(backbone);
                    }
                }
                "piecer_loader" | "tokenizer_loader" => {
                    let spec = resolve_loader_spec_from_value(key, val, hub)?;
                    if let Some(tok) = apply_model_loader_to_tokenizer(&spec)? {
                        pipe.set_tokenizer(tok);
                    }
                }
                unknown => {
                    return Err(SpacyError::Config(format!(
                        "unsupported setting '{unknown}' in [initialize.components] for CuratedTransformer"
                    )));
                }
            }
        }
        Ok(())
    });
}

/// Build a pre-populated [`TrainingDispatchRegistry`] with all `spacy-transformers` hooks.
#[must_use]
pub fn transformers_dispatch_registry() -> TrainingDispatchRegistry {
    let mut reg = TrainingDispatchRegistry::new();
    register_transformers_dispatch(&mut reg);
    reg
}

// ---------------------------------------------------------------------------
// 4. Convenience entry points (caller custom registries take precedence)
// ---------------------------------------------------------------------------

/// Creates a blank [`Language`] pipeline for `lang` with all `spacy-transformers`
/// and `spacy-curated-transformers` factories and registries pre-injected.
///
/// Corresponds to Python `spacy.blank(lang)` with `spacy-transformers` registered.
///
/// # Errors
///
/// Returns an error if `lang` is unregistered or registry construction fails.
///
/// # Examples
///
/// ```rust
/// use spacy_transformers::blank;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// assert_eq!(nlp.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, None, None, None)
}

/// Create a blank [`Language`] pipeline for `lang` with explicit optional custom registries
/// taking precedence over the default `spacy-transformers` registries.
pub fn blank_with_options(
    lang: &str,
    lang_registry: Option<&LanguageRegistry>,
    factory_registry: Option<&FactoryRegistry>,
    registry_hub: Option<&RegistryHub>,
) -> Result<Language> {
    let owned_factories = match factory_registry {
        Some(_) => None,
        None => Some(transformers_factory_registry()?),
    };
    let effective_factories = match (&factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_transformers::blank_with_options",
            )));
        }
    };
    let owned_hub = match registry_hub {
        Some(_) => None,
        None => Some(transformers_registry_hub()?),
    };
    let effective_hub = match (&registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_transformers::blank_with_options",
            )));
        }
    };

    let mut cfg = Config::new();
    let mut nlp_sec = ConfigSection::new();
    nlp_sec.insert("lang", ConfigValue::String(lang.to_string()));
    nlp_sec.insert("pipeline", ConfigValue::Array(Vec::new()));
    cfg.root_mut().insert("nlp", ConfigValue::Section(nlp_sec));
    from_config_with_options(
        &cfg,
        FromConfigOptions {
            lang_registry,
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..FromConfigOptions::default()
        },
    )
}

/// Assemble a [`Language`] pipeline from `config` with `spacy-transformers` factories and
/// registries pre-injected and listeners automatically connected.
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence and automatically wiring both `TransformerListener`
/// and `Tok2VecListener` channels.
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(transformers_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_transformers::from_config_with_options",
            )));
        }
    };
    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(transformers_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_transformers::from_config_with_options",
            )));
        }
    };

    let mut nlp = spacy_ml::from_config_with_options(
        config,
        FromConfigOptions {
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    let _connected = connect_transformer_listeners(&mut nlp)?;
    Ok(nlp)
}

/// Load a [`Language`] pipeline from `path` with `spacy-transformers` factories and registries
/// pre-injected and listeners automatically wired.
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from `path` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence and wiring both `TransformerListener` and
/// `Tok2VecListener` channels.
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(transformers_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_transformers::load_from_disk_with_options",
            )));
        }
    };
    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(transformers_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_transformers::load_from_disk_with_options",
            )));
        }
    };

    let mut nlp = spacy_ml::load_from_disk_with_options(
        path,
        FromConfigOptions {
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    let _connected = connect_transformer_listeners(&mut nlp)?;
    Ok(nlp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::underscore::ExtValue;
    use spacy_infra::config::ConfigSection;

    use crate::span_getters::resolve_registered_span_getter;

    #[test]
    fn registry_registers_all_namespaces_and_rejects_duplicates_and_bad_configs() {
        let mut hub = transformers_registry_hub().unwrap();
        let mut factories = transformers_factory_registry().unwrap();

        // Duplicate registration fails with SpacyError::Registry
        assert!(matches!(
            register_transformers_registries(&mut hub),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            register_transformers_factories(&mut factories),
            Err(SpacyError::Registry(_))
        ));

        // Span getters resolvable from both "misc" and "span_getters"
        for ns in ["misc", "span_getters"] {
            assert!(hub.contains(ns, DOC_SPANS_FACTORY));
            assert!(hub.contains(ns, SENT_SPANS_FACTORY));
            assert!(hub.contains(ns, STRIDED_SPANS_FACTORY));

            let mut cfg_sec = ConfigSection::new();
            cfg_sec.insert("window", ConfigValue::Int(64));
            cfg_sec.insert("stride", ConfigValue::Int(32));
            let sec = ResolvedSection::from_config_section(cfg_sec);
            let out = hub.resolve(ns, STRIDED_SPANS_FACTORY, sec).unwrap();
            let getter = out.downcast_ref::<SpanGetter>().unwrap();
            assert!(matches!(
                getter,
                SpanGetter::StridedSpans {
                    window: 64,
                    stride: 32
                }
            ));
        }

        // Registered SpanGetter serialization + RegistryHub roundtrip
        let mut cfg = BTreeMap::new();
        cfg.insert(String::from("window"), ExtValue::Int(16));
        cfg.insert(String::from("stride"), ExtValue::Int(8));
        let reg = resolve_registered_span_getter(&hub, STRIDED_SPANS_FACTORY, &cfg).unwrap();
        let bytes = reg.to_bytes().unwrap();
        let reloaded = SpanGetter::from_bytes(&bytes, Some(&hub)).unwrap();
        assert!(matches!(reloaded, SpanGetter::Registered { .. }));

        // Canonical curated listeners + aliases present
        for name in [
            "spacy-transformers.TransformerListener.v1",
            "spacy-transformers.TransformerModel.v3",
            "spacy-transformers.Tok2VecTransformer.v3",
            "spacy-curated-transformers.BertTransformer.v1",
            "spacy-curated-transformers.RobertaTransformer.v1",
            "spacy-curated-transformers.AlbertTransformer.v1",
            "spacy-curated-transformers.XlmrTransformer.v1",
            "spacy-curated-transformers.CamembertTransformer.v1",
            "spacy-curated-transformers.WithStridedSpans.v1",
            "spacy-curated-transformers.ScalarWeight.v1",
            "spacy-curated-transformers.TransformerLayersListener.v1",
            "spacy-curated-transformers.LastTransformerLayerListener.v1",
            "spacy-curated-transformers.LastHiddenListener.v1",
            "spacy-curated-transformers.ScalarWeightingListener.v1",
            "spacy-curated-transformers.ScalarWeightListener.v1",
            "spacy-curated-transformers.BertWordpieceEncoder.v1",
            "spacy-curated-transformers.XlmrSentencepieceEncoder.v1",
        ] {
            assert!(
                hub.contains("architectures", name),
                "missing architecture '{name}'"
            );
        }

        assert!(hub.contains("annotation_setters", NULL_ANNOTATION_SETTER_FACTORY));
        assert!(hub.contains("callbacks", GRADUAL_UNFREEZING_CALLBACK));
        assert!(hub.contains(
            "model_loaders",
            "spacy-curated-transformers.HFTransformerEncoderLoader.v1"
        ));

        // PyTorchCheckpointLoader strictly rejects .bin pickle paths
        let mut bin_sec = ConfigSection::new();
        bin_sec.insert(
            "path",
            ConfigValue::String(String::from("/tmp/pytorch_model.bin")),
        );
        assert!(matches!(
            hub.resolve(
                "model_loaders",
                "spacy-curated-transformers.PyTorchCheckpointLoader.v1",
                ResolvedSection::from_config_section(bin_sec),
            ),
            Err(SpacyError::Serialization { .. })
        ));

        // Missing required num_layers in ScalarWeight fails with SpacyError::Config
        assert!(matches!(
            hub.resolve("layers", SCALAR_WEIGHT_FACTORY, ResolvedSection::new()),
            Err(SpacyError::Config(_))
        ));

        // All 4 pipeline factories registered
        for f in [
            "transformer",
            "curated_transformer",
            "hf_text_pipe",
            "hf_token_pipe",
        ] {
            assert!(factories.has_factory(f), "missing factory '{f}'");
        }
    }

    #[test]
    fn hf_pipe_factories_enforce_strict_model_resolution_and_local_dir_loading() {
        use crate::hf_pipelines::{
            LabelConfig, ProblemType, SequenceClassificationModel, TokenClassificationModel,
        };
        use crate::pipeline::transformer::default_offline_wordpiece_tokenizer;
        use spacy_training::example::Example;
        use spacy_training::traits::{EvaluateOptions, LanguageTrainingExt};

        // Empty model rejected with SpacyError::Config (no silent random fallback)
        let empty_text_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"
pipeline = ["hf_text_pipe"]

[components]

[components.hf_text_pipe]
factory = "hf_text_pipe"
model = ""
"#,
        )
        .unwrap();
        assert!(matches!(
            from_config(&empty_text_cfg),
            Err(SpacyError::Config(_))
        ));

        // Missing local directory rejected with SpacyError::Io
        let missing_tok_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"
pipeline = ["hf_token_pipe"]

[components]

[components.hf_token_pipe]
factory = "hf_token_pipe"
model = "/nonexistent/spacy_trf_hf_token_dir"
"#,
        )
        .unwrap();
        assert!(matches!(
            from_config(&missing_tok_cfg),
            Err(SpacyError::Io(_))
        ));

        // Save synthetic local directories and assemble via from_config
        let tmp_root =
            std::env::temp_dir().join(format!("spacy_trf_reg_hf_pipes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let text_dir = tmp_root.join("seq_model");
        let tok_dir = tmp_root.join("tok_model");

        let tokenizer = default_offline_wordpiece_tokenizer().unwrap();
        let mut enc_cfg = EncoderConfig::bert(64, 8, 2, 2, 16);
        enc_cfg.max_position_embeddings = 32;
        enc_cfg.model_max_length = 24;
        enc_cfg.has_pooler = true;

        let seq_model = SequenceClassificationModel::from_config_random(
            enc_cfg.clone(),
            LabelConfig::from_labels(&["NEG", "POS"], ProblemType::SingleLabel).unwrap(),
            11,
            TrfDevice::Cpu,
        )
        .unwrap();
        seq_model.save_local_dir(&text_dir).unwrap();
        tokenizer.to_disk(text_dir.join("tokenizer.json")).unwrap();

        let tok_model = TokenClassificationModel::from_config_random(
            enc_cfg,
            LabelConfig::from_labels(&["B-PER", "I-PER"], ProblemType::SingleLabel).unwrap(),
            13,
            TrfDevice::Cpu,
        )
        .unwrap();
        tok_model.save_local_dir(&tok_dir).unwrap();
        tokenizer.to_disk(tok_dir.join("tokenizer.json")).unwrap();

        let cfg_str = format!(
            r#"
[nlp]
lang = "xx"
pipeline = ["hf_text_pipe", "hf_token_pipe"]

[components]

[components.hf_text_pipe]
factory = "hf_text_pipe"
model = "{}"

[components.hf_token_pipe]
factory = "hf_token_pipe"
model = "{}"
alignment_mode = "expand"
"#,
            text_dir.display(),
            tok_dir.display(),
        );
        let cfg = Config::from_str(&cfg_str).unwrap();
        let nlp = from_config(&cfg).unwrap();
        let doc = nlp.call("hello world").unwrap();
        assert_eq!(doc.cats().len(), 2);
        assert!(!doc.ents().is_empty());

        // Scorable dispatch works via evaluate_with_options
        let mut ref_doc = nlp.make_doc("hello world").unwrap();
        ref_doc.cats_mut().insert(String::from("POS"), 1.0);
        ref_doc.cats_mut().insert(String::from("NEG"), 0.0);
        let example = Example::new(doc, ref_doc).unwrap();
        let dispatch = transformers_dispatch_registry();
        let scores = nlp
            .evaluate_with_options(
                &[example],
                &EvaluateOptions {
                    dispatch: Some(&dispatch),
                    ..EvaluateOptions::default()
                },
            )
            .unwrap();
        assert!(scores.contains_key("cats_macro_f"));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }
}
