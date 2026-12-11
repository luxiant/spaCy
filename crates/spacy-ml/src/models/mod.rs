//! `spacy.ml` neural architecture builders and explicit [`RegistryHub`] registration
//! (`"architectures"`, `"layers"`, `"misc"`) (`DQ-131`).

pub mod edit_tree;
pub mod entity_linker;
pub mod parser;
pub mod spancat;
pub mod tagger;
pub mod textcat;
pub mod tok2vec;
pub mod tok2vec_listener;

use std::path::PathBuf;

use spacy_core::attrs::AttrId;
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};

use crate::thinc::combinators::{
    add, chain, clone_layer, concatenate, map_list, residual, tuplify, with_array, with_flatten,
    with_getitem, with_list, with_padded, with_ragged,
};
use crate::thinc::layers::{
    array2list, dropout, embed, expand_window, hash_embed, ints_getitem, layernorm, linear,
    list2array, list2padded, list2ragged, logistic, maxout, mish, noop, padded2list,
    parametric_attention, parametric_attention_v2, precomputable_affine, ragged2list, reduce_first,
    reduce_last, reduce_max, reduce_mean, reduce_sum, relu, sigmoid_activation, softmax,
    softmax_activation, softmax_v2, sparse_linear, sparse_linear_v2, static_vectors,
};
use crate::thinc::model::Model;

pub use edit_tree::{
    EditNode, EditTree, EditTrees, NULL_TREE_ID, build_edit_tree_lemmatizer_model,
};
pub use entity_linker::{
    CandidateGenerator, CustomCandidateBatchFn, CustomCandidateFn, KbFactory, build_nel_encoder_v1,
    build_nel_encoder_v2, set_nel_n_sents, span_maker,
};
pub use parser::{
    ParserStepModel, ParserStepTrainer, build_tb_parser_model, clear_unseen_classes,
    parser_output_dim, resize_parser_output, transition_model, unseen_classes_set,
};
pub use spancat::{
    CustomSuggesterFn, SpanSuggester, build_linear_logistic, build_mean_max_reducer,
    build_spancat_model, extract_spans,
};
pub use tagger::build_tagger_model;
pub use textcat::{
    build_bow_text_classifier, build_reduce_text_classifier, build_simple_cnn_text_classifier,
    build_text_classifier_v2, extract_ngrams,
};
pub use tok2vec::{
    attr_id_from_u64, build_hash_embed_cnn_tok2vec, build_tok2vec_model, char_embed,
    character_embed, extract_utf8_bytes, feature_extractor, get_tok2vec_width,
    maxout_window_encoder, mish_window_encoder, multi_hash_embed, parse_attr_id,
};
pub use tok2vec_listener::{
    ListenerCache, ListenerChannel, compute_batch_id, extract_listener_channel, find_listeners,
    tok2vec_listener,
};

// DD:DQ-131 — Register built-in spacy.ml architectures, layers, and misc factories explicitly into RegistryHub without global singletons.

// -----------------------------------------------------------------------------
// ResolvedSection extraction helpers
// -----------------------------------------------------------------------------

fn req_usize(sec: &ResolvedSection, key: &str) -> Result<usize> {
    match sec.get_value(key) {
        Some(ConfigValue::Int(v)) if *v >= 0 => Ok(*v as usize),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required integer parameter '{key}'"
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

fn opt_bool(sec: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(b)) => Ok(*b),
        Some(other) => Err(SpacyError::Config(format!(
            "expected boolean for '{key}', got {other:?}"
        ))),
    }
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

fn opt_string(sec: &ResolvedSection, key: &str, default: &str) -> Result<String> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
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
            "missing required array parameter '{key}'"
        ))),
    }
}

fn req_attr_list(sec: &ResolvedSection, key: &str) -> Result<Vec<AttrId>> {
    match sec.get_value(key) {
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(parse_attr_id(s)?),
                    ConfigValue::Int(v) if *v >= 0 => out.push(attr_id_from_u64(*v as u64)?),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected attribute string or ID in '{key}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected attribute array for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required attribute array '{key}'"
        ))),
    }
}

fn req_model(sec: &ResolvedSection, key: &str) -> Result<Model> {
    let model = sec.get_object_as::<Model>(key)?;
    Ok(model.clone())
}

fn register_if_absent<F>(hub: &mut RegistryHub, ns: &str, name: &str, factory: F) -> Result<()>
where
    F: Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync + 'static,
{
    if !hub.contains(ns, name) {
        hub.register(ns, name, factory)?;
    }
    Ok(())
}

/// Register all built-in `spacy-ml` factories under `"architectures"`, `"layers"`, and `"misc"`
/// into `hub` without touching any global state (`DQ-131`).
#[allow(clippy::too_many_lines)]
pub fn register_builtin_ml_registries(hub: &mut RegistryHub) -> Result<()> {
    // -------------------------------------------------------------------------
    // @architectures
    // -------------------------------------------------------------------------
    register_if_absent(hub, "architectures", "spacy.Tok2VecListener.v1", |sec| {
        let width = opt_usize(&sec, "width", None)?;
        let upstream = opt_string(&sec, "upstream", "*")?;
        Ok(Box::new(tok2vec_listener(width, upstream)))
    })?;

    for arch_name in ["spacy.MultiHashEmbed.v2", "spacy.MultiHashEmbed.v1"] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let width = req_usize(&sec, "width")?;
            let attrs = req_attr_list(&sec, "attrs")?;
            let rows = req_usize_list(&sec, "rows")?;
            let include_static_vectors = opt_bool(&sec, "include_static_vectors", false)?;
            Ok(Box::new(multi_hash_embed(
                width,
                attrs,
                rows,
                include_static_vectors,
            )?))
        })?;
    }

    register_if_absent(hub, "architectures", "spacy.CharacterEmbed.v2", |sec| {
        let width = req_usize(&sec, "width")?;
        let rows = req_usize(&sec, "rows")?;
        let n_m = req_usize(&sec, "nM")?;
        let n_c = req_usize(&sec, "nC")?;
        let include_static_vectors = opt_bool(&sec, "include_static_vectors", false)?;
        let feature = match sec.get_value("feature") {
            None | Some(ConfigValue::Null) => AttrId::Lower,
            Some(ConfigValue::String(s)) => parse_attr_id(s)?,
            Some(ConfigValue::Int(v)) if *v >= 0 => attr_id_from_u64(*v as u64)?,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "invalid CharacterEmbed feature: {other:?}"
                )));
            }
        };
        Ok(Box::new(character_embed(
            width,
            rows,
            n_m,
            n_c,
            include_static_vectors,
            feature,
        )?))
    })?;

    for arch_name in [
        "spacy.MaxoutWindowEncoder.v2",
        "spacy.MaxoutWindowEncoder.v1",
    ] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let width = req_usize(&sec, "width")?;
            let window_size = opt_usize_val(&sec, "window_size", 1)?;
            let maxout_pieces = opt_usize_val(&sec, "maxout_pieces", 3)?;
            let depth = opt_usize_val(&sec, "depth", 4)?;
            Ok(Box::new(maxout_window_encoder(
                width,
                window_size,
                maxout_pieces,
                depth,
            )?))
        })?;
    }

    register_if_absent(hub, "architectures", "spacy.MishWindowEncoder.v2", |sec| {
        let width = req_usize(&sec, "width")?;
        let window_size = opt_usize_val(&sec, "window_size", 1)?;
        let depth = opt_usize_val(&sec, "depth", 4)?;
        Ok(Box::new(mish_window_encoder(width, window_size, depth)?))
    })?;

    for arch_name in ["spacy.Tok2Vec.v2", "spacy.Tok2Vec.v1"] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let embed = req_model(&sec, "embed")?;
            let encode = req_model(&sec, "encode")?;
            Ok(Box::new(build_tok2vec_model(embed, encode)?))
        })?;
    }

    for arch_name in ["spacy.HashEmbedCNN.v2", "spacy.HashEmbedCNN.v1"] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let width = req_usize(&sec, "width")?;
            let depth = opt_usize_val(&sec, "depth", 4)?;
            let embed_size = opt_usize_val(&sec, "embed_size", 2000)?;
            let window_size = opt_usize_val(&sec, "window_size", 1)?;
            let maxout_pieces = opt_usize_val(&sec, "maxout_pieces", 3)?;
            let subword_features = opt_bool(&sec, "subword_features", true)?;
            let pretrained_vectors = opt_bool(&sec, "pretrained_vectors", false)?;
            Ok(Box::new(build_hash_embed_cnn_tok2vec(
                width,
                depth,
                embed_size,
                window_size,
                maxout_pieces,
                subword_features,
                pretrained_vectors,
            )?))
        })?;
    }

    register_if_absent(hub, "architectures", "spacy.Tagger.v2", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let n_o = opt_usize(&sec, "nO", None)?;
        let normalize = opt_bool(&sec, "normalize", false)?;
        Ok(Box::new(build_tagger_model(tok2vec, n_o, normalize)?))
    })?;

    for arch_name in [
        "spacy.TextCatBOW.v3",
        "spacy.TextCatBOW.v2",
        "spacy.TextCatBOW.v1",
    ] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let exclusive_classes = opt_bool(&sec, "exclusive_classes", false)?;
            let ngram_size = opt_usize_val(&sec, "ngram_size", 1)?;
            let no_output_layer = opt_bool(&sec, "no_output_layer", false)?;
            let n_o = opt_usize(&sec, "nO", None)?;
            let length = opt_usize_val(&sec, "length", 262_144)?;
            Ok(Box::new(build_bow_text_classifier(
                exclusive_classes,
                ngram_size,
                no_output_layer,
                n_o,
                length,
            )?))
        })?;
    }

    register_if_absent(hub, "architectures", "spacy.TextCatReduce.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let exclusive_classes = opt_bool(&sec, "exclusive_classes", false)?;
        let use_reduce_first = opt_bool(&sec, "use_reduce_first", false)?;
        let use_reduce_last = opt_bool(&sec, "use_reduce_last", false)?;
        let use_reduce_max = opt_bool(&sec, "use_reduce_max", false)?;
        let use_reduce_mean = opt_bool(&sec, "use_reduce_mean", true)?;
        let n_o = opt_usize(&sec, "nO", None)?;
        Ok(Box::new(build_reduce_text_classifier(
            tok2vec,
            exclusive_classes,
            use_reduce_first,
            use_reduce_last,
            use_reduce_max,
            use_reduce_mean,
            n_o,
        )?))
    })?;

    register_if_absent(hub, "architectures", "spacy.TextCatCNN.v2", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let exclusive_classes = opt_bool(&sec, "exclusive_classes", false)?;
        let n_o = opt_usize(&sec, "nO", None)?;
        Ok(Box::new(build_simple_cnn_text_classifier(
            tok2vec,
            exclusive_classes,
            n_o,
        )?))
    })?;

    register_if_absent(hub, "architectures", "spacy.TextCatEnsemble.v2", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let linear_model = req_model(&sec, "linear_model")?;
        let n_o = opt_usize(&sec, "nO", None)?;
        let exclusive_classes = opt_bool(&sec, "exclusive_classes", false)?;
        Ok(Box::new(build_text_classifier_v2(
            tok2vec,
            linear_model,
            n_o,
            exclusive_classes,
        )?))
    })?;

    register_if_absent(hub, "architectures", "spacy.SpanCategorizer.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let reducer = req_model(&sec, "reducer")?;
        let scorer = req_model(&sec, "scorer")?;
        Ok(Box::new(build_spancat_model(tok2vec, reducer, scorer)?))
    })?;

    register_if_absent(hub, "architectures", "spacy.EditTreeLemmatizer.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let n_o = opt_usize(&sec, "nO", None)?;
        let normalize = opt_bool(&sec, "normalize", false)?;
        Ok(Box::new(build_edit_tree_lemmatizer_model(
            tok2vec, n_o, normalize,
        )?))
    })?;

    for arch_name in [
        "spacy.TransitionBasedParser.v2",
        "spacy.TransitionBasedParser.v1",
        "spacy-legacy.TransitionBasedParser.v1",
    ] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let tok2vec = req_model(&sec, "tok2vec")?;
            let state_type = opt_string(&sec, "state_type", "parser")?;
            let extra_state_tokens = opt_bool(&sec, "extra_state_tokens", false)?;
            let hidden_width = opt_usize_val(&sec, "hidden_width", 64)?;
            let maxout_pieces = opt_usize_val(&sec, "maxout_pieces", 2)?;
            let use_upper = opt_bool(&sec, "use_upper", true)?;
            let n_o = opt_usize(&sec, "nO", None)?;
            Ok(Box::new(build_tb_parser_model(
                tok2vec,
                &state_type,
                extra_state_tokens,
                hidden_width,
                maxout_pieces,
                use_upper,
                n_o,
            )?))
        })?;
    }

    register_if_absent(hub, "architectures", "spacy.EntityLinker.v2", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let n_o = opt_usize(&sec, "nO", None)?;
        Ok(Box::new(build_nel_encoder_v2(tok2vec, n_o)?))
    })?;

    for arch_name in ["spacy.EntityLinker.v1", "spacy-legacy.EntityLinker.v1"] {
        register_if_absent(hub, "architectures", arch_name, |sec| {
            let tok2vec = req_model(&sec, "tok2vec")?;
            let n_o = opt_usize(&sec, "nO", None)?;
            Ok(Box::new(build_nel_encoder_v1(tok2vec, n_o)?))
        })?;
    }

    // -------------------------------------------------------------------------
    // @layers
    // -------------------------------------------------------------------------
    register_if_absent(hub, "layers", "spacy.PrecomputableAffine.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        let n_f = opt_usize(&sec, "nF", None)?;
        let n_p = opt_usize(&sec, "nP", None)?;
        Ok(Box::new(precomputable_affine(n_o, n_i, n_f, n_p)))
    })?;

    register_if_absent(hub, "layers", "spacy.TransitionModel.v1", |sec| {
        let tok2vec = req_model(&sec, "tok2vec")?;
        let lower = req_model(&sec, "lower")?;
        let upper = match sec.get_value("upper") {
            None | Some(ConfigValue::Null) => None,
            Some(_) => Some(req_model(&sec, "upper")?),
        };
        Ok(Box::new(transition_model(tok2vec, lower, upper, &[])))
    })?;

    register_if_absent(hub, "layers", "spacy.extract_spans.v1", |_sec| {
        Ok(Box::new(extract_spans()))
    })?;

    register_if_absent(hub, "layers", "tuplify.v1", |sec| {
        let layer1 = req_model(&sec, "layer1")?;
        let layer2 = req_model(&sec, "layer2")?;
        Ok(Box::new(tuplify(layer1, layer2)))
    })?;
    register_if_absent(hub, "layers", "spacy.FeatureExtractor.v1", |sec| {
        let columns = req_attr_list(&sec, "columns")?;
        Ok(Box::new(feature_extractor(columns)))
    })?;

    register_if_absent(hub, "layers", "spacy.CharEmbed.v1", |sec| {
        let n_m = req_usize(&sec, "nM")?;
        let n_c = req_usize(&sec, "nC")?;
        Ok(Box::new(char_embed(n_m, n_c)))
    })?;

    register_if_absent(hub, "layers", "spacy.StaticVectors.v2", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_m = opt_usize(&sec, "nM", None)?;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(static_vectors(n_o, n_m, Some(f64::from(drop)))))
    })?;

    register_if_absent(hub, "layers", "spacy.LinearLogistic.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        Ok(Box::new(build_linear_logistic(n_o, n_i)?))
    })?;

    register_if_absent(hub, "layers", "spacy.mean_max_reducer.v1", |sec| {
        let hidden_size = req_usize(&sec, "hidden_size")?;
        Ok(Box::new(build_mean_max_reducer(hidden_size)?))
    })?;

    register_if_absent(hub, "layers", "spacy.extract_ngrams.v1", |sec| {
        let ngram_size = opt_usize_val(&sec, "ngram_size", 1)?;
        let attr = match sec.get_value("attr") {
            None | Some(ConfigValue::Null) => AttrId::Orth,
            Some(ConfigValue::String(s)) => parse_attr_id(s)?,
            Some(ConfigValue::Int(v)) if *v >= 0 => attr_id_from_u64(*v as u64)?,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "invalid extract_ngrams attr: {other:?}"
                )));
            }
        };
        Ok(Box::new(extract_ngrams(ngram_size, attr)))
    })?;

    register_if_absent(hub, "layers", "Linear.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        Ok(Box::new(linear(n_o, n_i)))
    })?;

    register_if_absent(hub, "layers", "Maxout.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        let n_p = opt_usize_val(&sec, "nP", 2)?;
        let normalize = opt_bool(&sec, "normalize", false)?;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(maxout(
            n_o,
            n_i,
            n_p,
            Some(f64::from(drop)),
            normalize,
        )))
    })?;

    register_if_absent(hub, "layers", "Mish.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        let normalize = opt_bool(&sec, "normalize", false)?;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(mish(n_o, n_i, Some(f64::from(drop)), normalize)))
    })?;

    register_if_absent(hub, "layers", "Relu.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        let normalize = opt_bool(&sec, "normalize", false)?;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(relu(n_o, n_i, Some(f64::from(drop)), normalize)))
    })?;

    register_if_absent(hub, "layers", "Softmax.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        Ok(Box::new(softmax(n_o, n_i)))
    })?;

    register_if_absent(hub, "layers", "Softmax.v2", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_i = opt_usize(&sec, "nI", None)?;
        let normalize_outputs = opt_bool(&sec, "normalize_outputs", true)?;
        let temperature = opt_f32(&sec, "temperature", 1.0)?;
        Ok(Box::new(softmax_v2(
            n_o,
            n_i,
            normalize_outputs,
            f64::from(temperature),
        )))
    })?;

    register_if_absent(hub, "layers", "softmax_activation.v1", |_sec| {
        Ok(Box::new(softmax_activation()))
    })?;

    register_if_absent(hub, "layers", "Logistic.v1", |_sec| {
        Ok(Box::new(logistic()))
    })?;

    register_if_absent(hub, "layers", "sigmoid_activation.v1", |_sec| {
        Ok(Box::new(sigmoid_activation()))
    })?;

    register_if_absent(hub, "layers", "LayerNorm.v1", |sec| {
        let n_i = opt_usize(&sec, "nI", None)?;
        Ok(Box::new(layernorm(n_i)))
    })?;

    register_if_absent(hub, "layers", "Dropout.v1", |sec| {
        let rate = opt_f32(&sec, "rate", 0.0)?;
        Ok(Box::new(dropout(f64::from(rate))))
    })?;

    register_if_absent(hub, "layers", "expand_window.v1", |sec| {
        let window_size = opt_usize_val(&sec, "window_size", 1)?;
        Ok(Box::new(expand_window(window_size)))
    })?;

    register_if_absent(hub, "layers", "Embed.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let n_v = opt_usize(&sec, "nV", None)?;
        let column = opt_usize(&sec, "column", None)?;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(embed(n_o, n_v, column, Some(f64::from(drop)))))
    })?;

    register_if_absent(hub, "layers", "HashEmbed.v1", |sec| {
        let n_o = req_usize(&sec, "nO")?;
        let n_v = req_usize(&sec, "nV")?;
        let column = opt_usize(&sec, "column", None)?;
        let seed = opt_usize_val(&sec, "seed", 0)? as u32;
        let drop = opt_f32(&sec, "dropout", 0.0)?;
        Ok(Box::new(hash_embed(
            n_o,
            n_v,
            seed,
            column,
            Some(f64::from(drop)),
        )))
    })?;

    register_if_absent(hub, "layers", "SparseLinear.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let length = opt_usize_val(&sec, "length", 262_144)?;
        Ok(Box::new(sparse_linear(n_o, length)))
    })?;

    register_if_absent(hub, "layers", "SparseLinear.v2", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let length = opt_usize_val(&sec, "length", 262_144)?;
        Ok(Box::new(sparse_linear_v2(n_o, length)))
    })?;

    register_if_absent(hub, "layers", "ParametricAttention.v1", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        Ok(Box::new(parametric_attention(n_o)))
    })?;

    register_if_absent(hub, "layers", "ParametricAttention.v2", |sec| {
        let n_o = opt_usize(&sec, "nO", None)?;
        let key_transform = req_model(&sec, "key_transform").ok();
        Ok(Box::new(parametric_attention_v2(n_o, key_transform)))
    })?;

    register_if_absent(hub, "layers", "reduce_sum.v1", |_sec| {
        Ok(Box::new(reduce_sum()))
    })?;
    register_if_absent(hub, "layers", "reduce_mean.v1", |_sec| {
        Ok(Box::new(reduce_mean()))
    })?;
    register_if_absent(hub, "layers", "reduce_max.v1", |_sec| {
        Ok(Box::new(reduce_max()))
    })?;
    register_if_absent(hub, "layers", "reduce_first.v1", |_sec| {
        Ok(Box::new(reduce_first()))
    })?;
    register_if_absent(hub, "layers", "reduce_last.v1", |_sec| {
        Ok(Box::new(reduce_last()))
    })?;
    register_if_absent(hub, "layers", "list2array.v1", |_sec| {
        Ok(Box::new(list2array()))
    })?;
    register_if_absent(hub, "layers", "array2list.v1", |_sec| {
        Ok(Box::new(array2list()))
    })?;
    register_if_absent(hub, "layers", "list2ragged.v1", |_sec| {
        Ok(Box::new(list2ragged()))
    })?;
    register_if_absent(hub, "layers", "ragged2list.v1", |_sec| {
        Ok(Box::new(ragged2list()))
    })?;
    register_if_absent(hub, "layers", "list2padded.v1", |_sec| {
        Ok(Box::new(list2padded()))
    })?;
    register_if_absent(hub, "layers", "padded2list.v1", |_sec| {
        Ok(Box::new(padded2list()))
    })?;
    register_if_absent(hub, "layers", "noop.v1", |_sec| Ok(Box::new(noop())))?;
    register_if_absent(hub, "layers", "ints_getitem.v1", |sec| {
        let col = req_usize(&sec, "col")?;
        Ok(Box::new(ints_getitem(col)))
    })?;
    register_if_absent(hub, "layers", "with_array.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        let pad = opt_usize_val(&sec, "pad", 0)?;
        Ok(Box::new(with_array(layer, pad)))
    })?;
    register_if_absent(hub, "layers", "with_list.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(with_list(layer)))
    })?;
    register_if_absent(hub, "layers", "with_ragged.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(with_ragged(layer)))
    })?;
    register_if_absent(hub, "layers", "with_padded.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(with_padded(layer)))
    })?;
    register_if_absent(hub, "layers", "with_flatten.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(with_flatten(layer)))
    })?;
    register_if_absent(hub, "layers", "with_getitem.v1", |sec| {
        let idx = req_usize(&sec, "idx")?;
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(with_getitem(idx, layer)))
    })?;
    register_if_absent(hub, "layers", "map_list.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(map_list(layer)))
    })?;
    register_if_absent(hub, "layers", "residual.v1", |sec| {
        let layer = req_model(&sec, "layer")?;
        Ok(Box::new(residual(layer)))
    })?;
    register_if_absent(hub, "layers", "clone.v1", |sec| {
        let orig = req_model(&sec, "orig")?;
        let n = req_usize(&sec, "n")?;
        Ok(Box::new(clone_layer(&orig, n)))
    })?;
    register_if_absent(hub, "layers", "chain.v1", |sec| {
        let layer1 = req_model(&sec, "layer1")?;
        let layer2 = req_model(&sec, "layer2")?;
        Ok(Box::new(chain(vec![layer1, layer2])))
    })?;
    register_if_absent(hub, "layers", "concatenate.v1", |sec| {
        let layer1 = req_model(&sec, "layer1")?;
        let layer2 = req_model(&sec, "layer2")?;
        Ok(Box::new(concatenate(vec![layer1, layer2])))
    })?;
    register_if_absent(hub, "layers", "add.v1", |sec| {
        let layer1 = req_model(&sec, "layer1")?;
        let layer2 = req_model(&sec, "layer2")?;
        Ok(Box::new(add(vec![layer1, layer2])))
    })?;

    // -------------------------------------------------------------------------
    // @misc (SpanSuggesters)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "misc", "spacy.ngram_suggester.v1", |sec| {
        let sizes = req_usize_list(&sec, "sizes")?;
        Ok(Box::new(SpanSuggester::Ngram { sizes }))
    })?;

    register_if_absent(hub, "misc", "spacy.ngram_range_suggester.v1", |sec| {
        let min_size = req_usize(&sec, "min_size")?;
        let max_size = req_usize(&sec, "max_size")?;
        Ok(Box::new(SpanSuggester::NgramRange { min_size, max_size }))
    })?;

    register_if_absent(hub, "misc", "spacy.preset_spans_suggester.v1", |_sec| {
        Ok(Box::new(SpanSuggester::PresetSpans))
    })?;

    // -------------------------------------------------------------------------
    // @misc (EntityLinker candidate generators & KB factories)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "misc", "spacy.CandidateGenerator.v1", |_sec| {
        Ok(Box::new(CandidateGenerator::Default))
    })?;

    register_if_absent(hub, "misc", "spacy.CandidateBatchGenerator.v1", |_sec| {
        Ok(Box::new(CandidateGenerator::DefaultBatch))
    })?;

    register_if_absent(hub, "misc", "spacy.EmptyKB.v1", |sec| {
        let entity_vector_length = req_usize(&sec, "entity_vector_length")?;
        Ok(Box::new(KbFactory::EmptyV1 {
            entity_vector_length,
        }))
    })?;

    register_if_absent(hub, "misc", "spacy.EmptyKB.v2", |_sec| {
        Ok(Box::new(KbFactory::EmptyV2))
    })?;

    register_if_absent(hub, "misc", "spacy.KBFromFile.v1", |sec| {
        let kb_path = match sec.get_value("kb_path") {
            Some(ConfigValue::String(s)) => PathBuf::from(s),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string 'kb_path' for spacy.KBFromFile.v1, got {other:?}"
                )));
            }
            None => {
                return Err(SpacyError::Config(String::from(
                    "missing required 'kb_path' parameter for spacy.KBFromFile.v1",
                )));
            }
        };
        Ok(Box::new(KbFactory::FromFile { kb_path }))
    })?;

    Ok(())
}

/// Construct a fresh [`RegistryHub`] pre-populated with all built-in `spacy-ml`
/// `"architectures"`, `"layers"`, and `"misc"` entries (`DQ-131`).
pub fn builtin_registry_hub() -> Result<RegistryHub> {
    let mut hub = RegistryHub::new();
    register_builtin_ml_registries(&mut hub)?;
    Ok(hub)
}

/// Resolve a standalone `@architectures` or `@layers` [`ConfigSection`] into a [`Model`] using `hub`.
pub fn resolve_model_from_section(section: &ConfigSection, hub: &RegistryHub) -> Result<Model> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert("model", ConfigValue::Section(section.clone()));
    let resolved = wrapper.resolve(hub)?;
    let model = resolved.get_object_as::<Model>("model")?;
    Ok(model.clone())
}

/// Resolve a standalone `@misc` [`ConfigSection`] into a [`SpanSuggester`] using `hub`.
pub fn resolve_suggester_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<SpanSuggester> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert("suggester", ConfigValue::Section(section.clone()));
    let resolved = wrapper.resolve(hub)?;
    let suggester = resolved.get_object_as::<SpanSuggester>("suggester")?;
    Ok(suggester.clone())
}

/// Resolve a standalone `@misc` [`ConfigSection`] into a [`CandidateGenerator`] using `hub`.
pub fn resolve_candidate_generator_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<CandidateGenerator> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert("generate_candidates", ConfigValue::Section(section.clone()));
    let resolved = wrapper.resolve(hub)?;
    let generator = resolved.get_object_as::<CandidateGenerator>("generate_candidates")?;
    Ok(generator.clone())
}

/// Resolve a standalone `@misc` [`ConfigSection`] into a [`KbFactory`] using `hub`.
pub fn resolve_kb_factory_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<KbFactory> {
    let mut wrapper = Config::new();
    wrapper
        .root_mut()
        .insert("create_kb", ConfigValue::Section(section.clone()));
    let resolved = wrapper.resolve(hub)?;
    let kb_factory = resolved.get_object_as::<KbFactory>("create_kb")?;
    Ok(kb_factory.clone())
}
