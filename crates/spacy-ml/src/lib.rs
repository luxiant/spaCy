//! Layer 6 pure safe Rust lightweight `thinc` core, `spacy.ml` architectures and registries,
//! `TrainablePipe` / `Tok2Vec` + `Tok2VecListener`, non-transition neural pipeline components
//! (`Tagger`, `Morphologizer`, `Senter`, `TextCategorizer`, `SpanCategorizer`,
//! `EditTreeLemmatizer`), and unified assembly entry points (`DQ-125`~`DQ-140`).

#![deny(unsafe_code)]

pub(crate) mod diag;
pub mod models;
pub mod pipeline;
pub mod thinc;
pub mod util;

#[cfg(test)]
mod tests;

use std::path::Path;

use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::BlankOptions;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};

// DD:DQ-125 — Enforce #![deny(unsafe_code)] and unidirectional dependency spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra.
// DD:DQ-139 — Provide global-singleton-free blank, from_config, and load_from_disk injecting built-in languages, 16 factories, ML RegistryHub, and connect_tok2vec_listeners.

pub use models::{
    CustomSuggesterFn, EditNode, EditTree, EditTrees, ListenerCache, ListenerChannel, NULL_TREE_ID,
    SpanSuggester, attr_id_from_u64, build_bow_text_classifier, build_edit_tree_lemmatizer_model,
    build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
    build_reduce_text_classifier, build_simple_cnn_text_classifier, build_spancat_model,
    build_tagger_model, build_text_classifier_v2, build_tok2vec_model, builtin_registry_hub,
    char_embed, character_embed, compute_batch_id, extract_listener_channel, extract_ngrams,
    extract_spans, extract_utf8_bytes, feature_extractor, find_listeners, get_tok2vec_width,
    maxout_window_encoder, mish_window_encoder, multi_hash_embed, parse_attr_id,
    register_builtin_ml_registries, resolve_model_from_section, resolve_suggester_from_section,
    tok2vec_listener,
};
pub use pipeline::{
    DEFAULT_SPANCAT_KEY, EditTreeLemmatizer, Morphologizer, SENTER_LABELS, Senter, SpanCategorizer,
    Tagger, TextCategorizer, Tok2Vec, TrainablePipe, TrainablePipeCore, builtin_factory_registry,
    connect_tok2vec_listeners, register_builtin_factories,
};
pub use thinc::{
    Backprop, DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, GradCheckReport, Initializer, LayerOp,
    Model, ModelContext, Rng, ThincValue, check_model_grads, check_softmax_ce_grads,
};

fn resolve_lang_for_registry(lang: &str, registry: &LanguageRegistry) -> String {
    if registry.contains(lang) {
        lang.to_string()
    } else {
        spacy_rules::lang::resolve_lang_alias(lang).to_string()
    }
}

/// Create a blank [`Language`] pipeline for `lang` with all 16 built-in rule + neural factories
/// and the built-in ML [`spacy_infra::registry::RegistryHub`] pre-configured (`DQ-139`).
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Create a blank [`Language`] pipeline for `lang` with explicit [`BlankOptions`].
///
/// Respects caller-supplied `options.lang_registry`, `options.factory_registry`, and
/// `options.registry_hub`, falling back to built-in `spacy-ml` defaults only when omitted (`None`).
pub fn blank_with_options(lang: &str, mut options: BlankOptions<'_>) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(spacy_rules::lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in spacy_ml::blank_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(pipeline::builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_ml::blank_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(models::builtin_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_ml::blank_with_options",
            )));
        }
    };

    let effective_lang = resolve_lang_for_registry(lang, effective_lang_reg);
    if let Some(ref mut user_cfg) = options.config
        && let Ok(ConfigValue::String(cfg_lang)) = user_cfg.get_value("nlp.lang")
        && !cfg_lang.is_empty()
    {
        let resolved_cfg_lang = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
        if resolved_cfg_lang != effective_lang {
            return Err(SpacyError::domain(
                "E958",
                format!(
                    "Language code defined in config ({cfg_lang}) does not match language code of requested blank language '{effective_lang}'."
                ),
            ));
        }
        if cfg_lang != &effective_lang
            && let Some(ConfigValue::Section(nlp_sec)) = user_cfg.root_mut().get_mut("nlp")
        {
            nlp_sec.insert("lang", ConfigValue::String(effective_lang.clone()));
        }
    }

    spacy_language::blank_with_options(
        &effective_lang,
        BlankOptions {
            vocab: options.vocab,
            config: options.config,
            meta: options.meta,
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: Some(effective_hub),
        },
    )
}

/// Assemble a [`Language`] pipeline from `config` using built-in languages, all 16 factories,
/// `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners` (`DQ-139`).
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`].
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(spacy_rules::lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in spacy_ml::from_config_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(pipeline::builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_ml::from_config_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(models::builtin_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_ml::from_config_with_options",
            )));
        }
    };

    let mut normalized_cfg = config.clone();
    if let Ok(ConfigValue::String(cfg_lang)) = normalized_cfg.get_value("nlp.lang") {
        let resolved = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
        if resolved != *cfg_lang
            && let Some(ConfigValue::Section(nlp_sec)) = normalized_cfg.root_mut().get_mut("nlp")
        {
            nlp_sec.insert("lang", ConfigValue::String(resolved));
        }
    }

    let mut nlp = Language::from_config_with_options(
        &normalized_cfg,
        FromConfigOptions {
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

/// Load a [`Language`] pipeline from `path` using built-in languages, all 16 factories,
/// `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners` (`DQ-139`).
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from `path` with explicit [`FromConfigOptions`].
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let dir = spacy_core::util::ensure_path(path);
    if !dir.exists() {
        return Err(SpacyError::domain(
            "E052",
            format!("Can't find model directory '{}'.", dir.display()),
        ));
    }
    let cfg_path = dir.join("config.cfg");
    if !cfg_path.exists() {
        return Err(SpacyError::domain(
            "E053",
            format!("Could not read config.cfg from '{}'.", dir.display()),
        ));
    }
    let config = Config::from_file(&cfg_path)?;
    let exclude_owned: Vec<String> = options.exclude.iter().map(|s| (*s).to_string()).collect();
    let exclude_refs: Vec<&str> = exclude_owned.iter().map(String::as_str).collect();
    let mut nlp = from_config_with_options(&config, options)?;
    nlp.from_disk(&dir, &exclude_refs)?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}
