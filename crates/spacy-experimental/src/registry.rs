//! Explicit, global-singleton-free registration contracts for `spacy-experimental`.
//!
//! Provides:
//! - [`register_experimental_factories`] / [`experimental_factory_registry`]
//! - [`register_experimental_registries`] / [`experimental_registry_hub`]
//! - [`register_experimental_dispatch`] / [`experimental_dispatch_registry`]

use std::path::Path;

use spacy_infra::config::{Config, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::BlankOptions;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::FactoryRegistry;
use spacy_ml::pipeline::connect_tok2vec_listeners_with;
use spacy_ml::thinc::model::Model;
use spacy_training::registry::builtin_training_registry_hub;
use spacy_training::traits::TrainingDispatchRegistry;

use crate::biaffine::{
    ArcLabeler, ArcPredicter, register_arc_labeler_factory, register_arc_predicter_factory,
};
use crate::char_tokenizer::{
    CharNerTokenizer, CharTaggerTokenizer, char_pretokenizer_factory,
    register_char_ner_tokenizer_factory, register_char_tagger_tokenizer_factory,
};
use crate::coref::{
    CoreferenceResolver, DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX, SpanCleaner,
    SpanResolver, build_coref_model, build_span_resolver_model, coref_clusterer_layer,
    head_data_provider, lstm_layer, make_coref_scorer, make_span_resolver_scorer,
    register_coref_factory, register_span_cleaner_factory, register_span_resolver_factory,
    span_resolver_layer,
};
use crate::layers::{
    bilinear_layer, build_bilinear, build_pairwise_bilinear, build_span_finder_model, flattener,
    pairwise_bilinear_layer,
};
use crate::scorers::{
    make_arc_labeler_scorer, make_arc_predicter_scorer, make_biaffine_parser_scorer,
    make_span_finder_scorer, make_tokenizer_scorer, make_tokenizer_senter_scorer,
};
use crate::span_finder::{
    DEFAULT_PREDICTED_KEY, DEFAULT_TRAINING_KEY, SpanFinder, register_span_finder_factory,
};
use crate::suggesters::{
    chunk_suggester, ngram_chunk_suggester, ngram_sentence_suggester, ngram_subtree_suggester,
    sentence_suggester, span_finder_suggester, subtree_suggester,
};

// DD:DQ-262 — Provide explicit FactoryRegistry, RegistryHub, and TrainingDispatchRegistry registration without global singletons, rejecting duplicates with SpacyError::Registry.
// DD:DQ-279 — Integrate all 8 upstream setup.cfg factories, 5 architectures, 7 @misc suggesters, 8 @scorers, and coref/span_resolver/span_cleaner dispatch hooks.

fn req_model(sec: &ResolvedSection, key: &str) -> Result<Model> {
    let model = sec.get_object_as::<Model>(key)?;
    Ok(model.clone())
}

fn req_string(sec: &ResolvedSection, key: &str) -> Result<String> {
    match sec.get_value(key) {
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required string parameter '{key}'"
        ))),
    }
}

fn opt_string(sec: &ResolvedSection, key: &str, default: &str) -> Result<String> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
        ))),
    }
}

fn opt_usize(sec: &ResolvedSection, key: &str, default: Option<usize>) -> Result<Option<usize>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => Ok(Some(*v as usize)),
        Some(other) => Err(SpacyError::Config(format!(
            "expected optional non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_usize_val(sec: &ResolvedSection, key: &str, default: usize) -> Result<usize> {
    Ok(opt_usize(sec, key, Some(default))?.unwrap_or(default))
}

fn opt_f32(sec: &ResolvedSection, key: &str, default: f32) -> Result<f32> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(f)) => Ok(*f as f32),
        Some(ConfigValue::Int(i)) => Ok(*i as f32),
        Some(other) => Err(SpacyError::Config(format!(
            "expected float for '{key}', got {other:?}"
        ))),
    }
}

fn req_usize_list(sec: &ResolvedSection, key: &str) -> Result<Vec<usize>> {
    match sec.get_value(key) {
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::Int(v) if *v >= 0 => out.push(*v as usize),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected non-negative integer in '{key}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected integer array for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required integer array parameter '{key}'"
        ))),
    }
}

/// Register all eight `spacy-experimental` pipeline component factories into `registry`.
///
/// Duplicate factory names fail explicitly with [`SpacyError::Registry`].
pub fn register_experimental_factories(registry: &mut FactoryRegistry) -> Result<()> {
    register_char_tagger_tokenizer_factory(registry)?;
    register_char_ner_tokenizer_factory(registry)?;
    register_span_finder_factory(registry)?;
    register_arc_predicter_factory(registry)?;
    register_arc_labeler_factory(registry)?;
    register_coref_factory(registry)?;
    register_span_resolver_factory(registry)?;
    register_span_cleaner_factory(registry)?;
    Ok(())
}

/// Build a [`FactoryRegistry`] containing all 21 built-in spaCy factories plus all 8
/// `spacy-experimental` factories.
pub fn experimental_factory_registry() -> Result<FactoryRegistry> {
    let mut registry = spacy_ml::builtin_factory_registry()?;
    register_experimental_factories(&mut registry)?;
    Ok(registry)
}

/// Register all `spacy-experimental` entries into `hub` across `"tokenizers"`,
/// `"architectures"`, `"layers"`, `"misc"`, and `"scorers"`.
///
/// Duplicate names fail explicitly with [`SpacyError::Registry`].
pub fn register_experimental_registries(hub: &mut RegistryHub) -> Result<()> {
    // @tokenizers
    hub.register(
        "tokenizers",
        "spacy-experimental.char_pretokenizer.v1",
        |_sec| Ok(Box::new(char_pretokenizer_factory())),
    )?;

    // @architectures
    hub.register("architectures", "spacy-experimental.SpanFinder.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let scorer = req_model(&sec, "scorer")?;
        Ok(Box::new(build_span_finder_model(tok2vec, scorer)?))
    })?;
    hub.register(
        "architectures",
        "spacy-experimental.PairwiseBilinear.v1",
        |sec| {
            let tok2vec = req_model(&sec, "tok2vec")?;
            let n_o = opt_usize(&sec, "nO", Some(1))?;
            let hidden_width = opt_usize_val(&sec, "hidden_width", 128)?;
            let dropout = opt_f32(&sec, "dropout", 0.1)?;
            Ok(Box::new(build_pairwise_bilinear(
                tok2vec,
                n_o,
                hidden_width,
                dropout,
            )?))
        },
    )?;
    hub.register("architectures", "spacy-experimental.Bilinear.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let n_o = opt_usize(&sec, "nO", None)?;
        let hidden_width = opt_usize_val(&sec, "hidden_width", 128)?;
        let dropout = opt_f32(&sec, "dropout", 0.1)?;
        Ok(Box::new(build_bilinear(
            tok2vec,
            n_o,
            hidden_width,
            dropout,
        )?))
    })?;
    hub.register("architectures", "spacy-experimental.Coref.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let distance_embedding_size = opt_usize_val(&sec, "distance_embedding_size", 20)?;
        let hidden_size = opt_usize_val(&sec, "hidden_size", 1024)?;
        let depth = opt_usize_val(&sec, "depth", 1)?;
        let dropout = opt_f32(&sec, "dropout", 0.3)?;
        let antecedent_limit = opt_usize_val(&sec, "antecedent_limit", 50)?;
        let antecedent_batch_size = opt_usize_val(&sec, "antecedent_batch_size", 512)?;
        Ok(Box::new(build_coref_model(
            tok2vec,
            distance_embedding_size,
            hidden_size,
            depth,
            dropout,
            antecedent_limit,
            antecedent_batch_size,
        )?))
    })?;
    hub.register(
        "architectures",
        "spacy-experimental.SpanResolver.v1",
        |sec| {
            let tok2vec = req_model(&sec, "tok2vec")?;
            let hidden_size = opt_usize_val(&sec, "hidden_size", 1024)?;
            let distance_embedding_size = opt_usize_val(&sec, "distance_embedding_size", 64)?;
            let conv_channels = opt_usize_val(&sec, "conv_channels", 4)?;
            let window_size = opt_usize_val(&sec, "window_size", 1)?;
            let max_distance = opt_usize_val(&sec, "max_distance", 128)?;
            let prefix = opt_string(&sec, "prefix", DEFAULT_CLUSTER_HEAD_PREFIX)?;
            Ok(Box::new(build_span_resolver_model(
                tok2vec,
                hidden_size,
                distance_embedding_size,
                conv_channels,
                window_size,
                max_distance,
                prefix,
            )?))
        },
    )?;

    // @layers
    hub.register("layers", "spacy-experimental.Flattener.v1", |_sec| {
        Ok(Box::new(flattener()))
    })?;
    hub.register(
        "layers",
        "spacy-experimental.PairwiseBilinearLayer.v1",
        |sec| {
            let n_i = opt_usize(&sec, "nI", None)?;
            let n_o = opt_usize(&sec, "nO", Some(1))?;
            let hidden_width = opt_usize_val(&sec, "hidden_width", 128)?;
            let dropout = opt_f32(&sec, "dropout", 0.1)?;
            Ok(Box::new(pairwise_bilinear_layer(
                n_i,
                n_o,
                hidden_width,
                dropout,
            )?))
        },
    )?;
    hub.register("layers", "spacy-experimental.BilinearLayer.v1", |sec| {
        let n_i = opt_usize(&sec, "nI", None)?;
        let n_o = opt_usize(&sec, "nO", None)?;
        let hidden_width = opt_usize_val(&sec, "hidden_width", 128)?;
        let dropout = opt_f32(&sec, "dropout", 0.1)?;
        Ok(Box::new(bilinear_layer(n_i, n_o, hidden_width, dropout)?))
    })?;
    hub.register("layers", "spacy-experimental.Lstm.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        Ok(Box::new(lstm_layer(n_o, n_i)?))
    })?;
    hub.register("layers", "spacy-experimental.CorefClusterer.v1", |sec| {
        let n_i = opt_usize(&sec, "nI", None)?;
        let distance_embedding_size = opt_usize_val(&sec, "distance_embedding_size", 20)?;
        let hidden_size = opt_usize_val(&sec, "hidden_size", 1024)?;
        let depth = opt_usize_val(&sec, "depth", 1)?;
        let dropout = opt_f32(&sec, "dropout", 0.3)?;
        let antecedent_limit = opt_usize_val(&sec, "antecedent_limit", 50)?;
        let antecedent_batch_size = opt_usize_val(&sec, "antecedent_batch_size", 512)?;
        Ok(Box::new(coref_clusterer_layer(
            n_i,
            distance_embedding_size,
            hidden_size,
            depth,
            dropout,
            antecedent_limit,
            antecedent_batch_size,
        )?))
    })?;
    hub.register("layers", "spacy-experimental.HeadDataProvider.v1", |sec| {
        let prefix = opt_string(&sec, "prefix", DEFAULT_CLUSTER_HEAD_PREFIX)?;
        Ok(Box::new(head_data_provider(prefix)?))
    })?;
    hub.register("layers", "spacy-experimental.SpanResolverLayer.v1", |sec| {
        let n_i = opt_usize(&sec, "nI", None)?;
        let hidden_size = opt_usize_val(&sec, "hidden_size", 1024)?;
        let distance_embedding_size = opt_usize_val(&sec, "distance_embedding_size", 64)?;
        let conv_channels = opt_usize_val(&sec, "conv_channels", 4)?;
        let window_size = opt_usize_val(&sec, "window_size", 1)?;
        let max_distance = opt_usize_val(&sec, "max_distance", 128)?;
        let dropout = opt_f32(&sec, "dropout", 0.3)?;
        Ok(Box::new(span_resolver_layer(
            n_i,
            hidden_size,
            distance_embedding_size,
            conv_channels,
            window_size,
            max_distance,
            dropout,
        )?))
    })?;

    // @misc (7 candidate span suggesters)
    hub.register(
        "misc",
        "spacy-experimental.span_finder_suggester.v1",
        |sec| {
            let key = req_string(&sec, "candidates_key")?;
            Ok(Box::new(span_finder_suggester(key)?))
        },
    )?;
    hub.register("misc", "spacy-experimental.subtree_suggester.v1", |_sec| {
        Ok(Box::new(subtree_suggester()))
    })?;
    hub.register(
        "misc",
        "spacy-experimental.ngram_subtree_suggester.v1",
        |sec| {
            let sizes = req_usize_list(&sec, "sizes")?;
            Ok(Box::new(ngram_subtree_suggester(sizes)?))
        },
    )?;
    hub.register("misc", "spacy-experimental.chunk_suggester.v1", |_sec| {
        Ok(Box::new(chunk_suggester()))
    })?;
    hub.register(
        "misc",
        "spacy-experimental.ngram_chunk_suggester.v1",
        |sec| {
            let sizes = req_usize_list(&sec, "sizes")?;
            Ok(Box::new(ngram_chunk_suggester(sizes)?))
        },
    )?;
    hub.register("misc", "spacy-experimental.sentence_suggester.v1", |_sec| {
        Ok(Box::new(sentence_suggester()))
    })?;
    hub.register(
        "misc",
        "spacy-experimental.ngram_sentence_suggester.v1",
        |sec| {
            let sizes = req_usize_list(&sec, "sizes")?;
            Ok(Box::new(ngram_sentence_suggester(sizes)?))
        },
    )?;

    // @scorers (4 upstream + 2 DQ-268 aliases)
    hub.register(
        "scorers",
        "spacy-experimental.tokenizer_scorer.v1",
        |_sec| Ok(Box::new(make_tokenizer_scorer())),
    )?;
    hub.register(
        "scorers",
        "spacy-experimental.tokenizer_senter_scorer.v1",
        |_sec| Ok(Box::new(make_tokenizer_senter_scorer())),
    )?;
    hub.register(
        "scorers",
        "spacy-experimental.span_finder_scorer.v1",
        |sec| {
            let predicted_key = opt_string(&sec, "predicted_key", DEFAULT_PREDICTED_KEY)?;
            let training_key = opt_string(&sec, "training_key", DEFAULT_TRAINING_KEY)?;
            Ok(Box::new(make_span_finder_scorer(
                predicted_key,
                training_key,
            )))
        },
    )?;
    hub.register(
        "scorers",
        "spacy-experimental.biaffine_parser_scorer.v1",
        |_sec| Ok(Box::new(make_biaffine_parser_scorer())),
    )?;
    hub.register(
        "scorers",
        "spacy-experimental.arc_predicter_scorer.v1",
        |_sec| Ok(Box::new(make_arc_predicter_scorer())),
    )?;
    hub.register(
        "scorers",
        "spacy-experimental.arc_labeler_scorer.v1",
        |_sec| Ok(Box::new(make_arc_labeler_scorer())),
    )?;
    hub.register("scorers", "spacy-experimental.coref_scorer.v1", |sec| {
        let prefix = opt_string(&sec, "span_cluster_prefix", DEFAULT_CLUSTER_PREFIX)?;
        Ok(Box::new(make_coref_scorer(prefix)))
    })?;
    hub.register(
        "scorers",
        "spacy-experimental.span_resolver_scorer.v1",
        |sec| {
            let input_prefix = opt_string(&sec, "input_prefix", DEFAULT_CLUSTER_HEAD_PREFIX)?;
            let output_prefix = opt_string(&sec, "output_prefix", DEFAULT_CLUSTER_PREFIX)?;
            Ok(Box::new(make_span_resolver_scorer(
                input_prefix,
                output_prefix,
            )))
        },
    )?;

    Ok(())
}

/// Build a [`RegistryHub`] containing all built-in spaCy training/ML registries plus all
/// `spacy-experimental` registries.
pub fn experimental_registry_hub() -> Result<RegistryHub> {
    let mut hub = builtin_training_registry_hub()?;
    register_experimental_registries(&mut hub)?;
    Ok(hub)
}

/// Register all trainable and scorable `spacy-experimental` components into `dispatch`.
pub fn register_experimental_dispatch(dispatch: &mut TrainingDispatchRegistry) {
    dispatch.register_trainable_pipe::<CharTaggerTokenizer>();
    dispatch.register_trainable_pipe::<CharNerTokenizer>();
    dispatch.register_trainable_pipe::<SpanFinder>();
    dispatch.register_trainable_pipe::<ArcPredicter>();
    dispatch.register_trainable_pipe::<ArcLabeler>();
    dispatch.register_trainable_pipe::<CoreferenceResolver>();
    dispatch.register_trainable_pipe::<SpanResolver>();
    dispatch.register_scorable::<SpanCleaner>();
}

/// Build a [`TrainingDispatchRegistry`] pre-populated with all `spacy-experimental`
/// trainable and scorable components.
#[must_use]
pub fn experimental_dispatch_registry() -> TrainingDispatchRegistry {
    let mut dispatch = TrainingDispatchRegistry::new();
    register_experimental_dispatch(&mut dispatch);
    dispatch
}

/// Constructs a blank [`Language`] pipeline with all built-in and `spacy-experimental`
/// component factories and registries pre-registered.
///
/// Corresponds to Python `spacy.blank(lang)` with `spacy-experimental` entry points loaded.
///
/// # Errors
///
/// Returns an error if `lang` is unknown or registry construction fails.
///
/// # Differences from Upstream
///
/// Injects registries explicitly without mutating global Python entry points.
///
/// # Examples
///
/// ```rust
/// use spacy_experimental::{blank, experimental_registry_hub};
/// use spacy_language::AddPipeOptions;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let hub = experimental_registry_hub()?;
/// let mut nlp = blank("en")?;
/// nlp.add_pipe_with_hub("experimental_span_finder", AddPipeOptions::default(), Some(&hub))?;
/// assert_eq!(nlp.pipe_names(), vec!["experimental_span_finder"]);
/// # Ok(())
/// # }
/// ```
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Construct a blank [`Language`] pipeline with `spacy-experimental` defaults while giving
/// caller-supplied custom registries precedence.
pub fn blank_with_options(lang: &str, options: BlankOptions<'_>) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(experimental_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_experimental::blank_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(experimental_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_experimental::blank_with_options",
            )));
        }
    };

    spacy_ml::blank_with_options(
        lang,
        BlankOptions {
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )
}

/// Assemble a [`Language`] pipeline from `config` with `spacy-experimental` factories,
/// registries, and `Tok2VecListener` wiring.
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence and wiring `Tok2VecListener` channels for experimental
/// components.
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(experimental_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_experimental::from_config_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(experimental_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_experimental::from_config_with_options",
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
    let dispatch = experimental_dispatch_registry();
    connect_tok2vec_listeners_with(&mut nlp, |pipe| dispatch.model_ref(pipe))?;
    Ok(nlp)
}

/// Load a [`Language`] pipeline from `path` with `spacy-experimental` factories, registries, and
/// `Tok2VecListener` wiring.
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from `path` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence.
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(experimental_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_experimental::load_from_disk_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(experimental_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_experimental::load_from_disk_with_options",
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
    let dispatch = experimental_dispatch_registry();
    connect_tok2vec_listeners_with(&mut nlp, |pipe| dispatch.model_ref(pipe))?;
    Ok(nlp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_registration_and_missing_keys_fail_explicitly() {
        let mut factories = experimental_factory_registry().unwrap();
        let dup_factory = register_experimental_factories(&mut factories);
        assert!(matches!(dup_factory, Err(SpacyError::Registry { .. })));

        let mut hub = experimental_registry_hub().unwrap();
        let dup_hub = register_experimental_registries(&mut hub);
        assert!(matches!(dup_hub, Err(SpacyError::Registry { .. })));

        // Missing required key in @misc suggester -> SpacyError::Config.
        let bad_cfg = Config::from_str(
            r#"
[suggester]
@misc = "spacy-experimental.span_finder_suggester.v1"
"#,
        )
        .unwrap();
        assert!(matches!(bad_cfg.resolve(&hub), Err(SpacyError::Config(_))));

        // Unknown @misc entry -> SpacyError::Registry.
        let unknown_cfg = Config::from_str(
            r#"
[suggester]
@misc = "spacy-experimental.does_not_exist.v1"
"#,
        )
        .unwrap();
        assert!(matches!(
            unknown_cfg.resolve(&hub),
            Err(SpacyError::Registry { .. })
        ));
    }

    #[test]
    fn blank_and_from_config_wire_tok2vec_listener_for_experimental_pipes() {
        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "sentencizer", "arc_predicter", "arc_labeler"]

[components]

[components.tok2vec]
factory = "tok2vec"

[components.sentencizer]
factory = "sentencizer"

[components.arc_predicter]
factory = "experimental_arc_predicter"

[components.arc_predicter.model]
@architectures = "spacy-experimental.PairwiseBilinear.v1"
hidden_width = 16
nO = 1
dropout = 0.0

[components.arc_predicter.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 96
upstream = "*"

[components.arc_labeler]
factory = "experimental_arc_labeler"

[components.arc_labeler.model]
@architectures = "spacy-experimental.Bilinear.v1"
hidden_width = 16
dropout = 0.0

[components.arc_labeler.model.tok2vec]
@architectures = "spacy.Tok2VecListener.v1"
width = 96
upstream = "*"
"#,
        )
        .unwrap();

        let nlp = from_config(&cfg).unwrap();
        let t2v = nlp
            .get_pipe("tok2vec")
            .unwrap()
            .as_any()
            .downcast_ref::<spacy_ml::pipeline::Tok2Vec>()
            .unwrap();
        assert_eq!(t2v.listener_count(), 2);
    }
}
