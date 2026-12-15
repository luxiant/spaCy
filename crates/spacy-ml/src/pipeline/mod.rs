//! Layer 6 neural pipeline components, Layer 5/6 rule pipeline re-exports,
//! and built-in 21-factory registration (`DQ-132`~`DQ-139`, `DQ-150`~`DQ-157`).

pub mod edit_tree_lemmatizer;
pub mod entity_linker;
pub mod morphologizer;
pub mod ner;
pub mod parser;
pub mod senter;
pub mod spancat;
pub mod tagger;
pub mod textcat;
pub mod tok2vec;
pub mod trainable;
pub mod transition_parser;

use spacy_infra::error::Result;

pub use spacy_rules::pipeline::{
    AttributeRuler, AttributeRulerRule, CustomSpanFilterFn, DEFAULT_ENT_ID_SEP,
    DEFAULT_PUNCT_CHARS, DEFAULT_SPANS_KEY, DEFAULT_SUBTOK_LABEL, EntityRuler, EntityRulerOptions,
    EntityRulerPattern, FIRST_LONGEST_SPANS_FILTER, FactoryContext, FactoryMeta, FactoryRegistry,
    FunctionPipe, Lemmatizer, LemmatizerLangRules, LemmatizerMode, MergeEntities, MergeSubtokens,
    PRIORITIZE_EXISTING_ENTS_FILTER, PRIORITIZE_NEW_ENTS_FILTER, Pipe, RulerPattern, Sentencizer,
    SpanFilterPolicy, SpanRuler, SpanRulerOptions, SpanRulerPattern, attribute_ruler,
    attribute_ruler_factory_meta, entity_ruler, entity_ruler_factory_meta, functions, lemmatizer,
    lemmatizer_factory_meta, merge_entities, merge_entities_factory_meta, merge_subtokens,
    merge_subtokens_factory_meta, register_attribute_ruler_factory, register_entity_ruler_factory,
    register_function_factories, register_lemmatizer_factory, register_sentencizer_factory,
    register_span_ruler_factory, sentencizer, sentencizer_factory_meta, span_ruler,
    span_ruler_factory_meta,
};

pub use edit_tree_lemmatizer::{
    EditTreeLemmatizer, edit_tree_lemmatizer_factory_meta, register_edit_tree_lemmatizer_factory,
};
pub use entity_linker::{
    ENTITY_LINKER_NIL, EntityLinker, EntityLinkerOptions, entity_linker_factory_meta,
    register_entity_linker_factory,
};
pub use morphologizer::{
    Morphologizer, morphologizer_factory_meta, register_morphologizer_factory,
};
pub use ner::{EntityRecognizer, beam_ner_factory_meta, ner_factory_meta, register_ner_factories};
pub use parser::{
    DependencyParser, beam_parser_factory_meta, parser_factory_meta, register_parser_factories,
};
pub use senter::{SENTER_LABELS, Senter, register_senter_factory, senter_factory_meta};
pub use spancat::{
    DEFAULT_SPANCAT_KEY, SpanCategorizer, register_spancat_factories, spancat_factory_meta,
    spancat_singlelabel_factory_meta,
};
pub use tagger::{Tagger, register_tagger_factory, tagger_factory_meta};
pub use textcat::{
    TextCategorizer, register_textcat_factories, textcat_factory_meta,
    textcat_multilabel_factory_meta,
};
pub use tok2vec::{
    Tok2Vec, connect_tok2vec_listeners, connect_tok2vec_listeners_with, register_tok2vec_factory,
    set_pipeline_ops, set_pipeline_ops_with, tok2vec_factory_meta,
};
pub use trainable::{TrainablePipe, TrainablePipeCore};
pub use transition_parser::{TransitionParserCore, TransitionParserOptions};

// DD:DQ-139 — Re-export spacy_rules::pipeline without global singletons.
// DD:DQ-157 — Expand built-in factory registry to all 21 factories (7 rule + 14 neural).

/// Register all 21 built-in pipeline component factories into `registry`:
/// - 7 rule components: `"sentencizer"`, `"merge_entities"`, `"merge_subtokens"`,
///   `"entity_ruler"`, `"attribute_ruler"`, `"span_ruler"`, `"lemmatizer"`.
/// - 14 neural components: `"tok2vec"`, `"tagger"`, `"morphologizer"`, `"senter"`,
///   `"textcat"`, `"textcat_multilabel"`, `"spancat"`, `"spancat_singlelabel"`,
///   `"trainable_lemmatizer"`, `"parser"`, `"beam_parser"`, `"ner"`, `"beam_ner"`,
///   `"entity_linker"`.
pub fn register_builtin_factories(registry: &mut FactoryRegistry) -> Result<()> {
    spacy_rules::pipeline::register_builtin_factories(registry)?;
    if !registry.has_factory("tok2vec") {
        register_tok2vec_factory(registry)?;
    }
    if !registry.has_factory("tagger") {
        register_tagger_factory(registry)?;
    }
    if !registry.has_factory("morphologizer") {
        register_morphologizer_factory(registry)?;
    }
    if !registry.has_factory("senter") {
        register_senter_factory(registry)?;
    }
    if !registry.has_factory("textcat") || !registry.has_factory("textcat_multilabel") {
        register_textcat_factories(registry)?;
    }
    if !registry.has_factory("spancat") || !registry.has_factory("spancat_singlelabel") {
        register_spancat_factories(registry)?;
    }
    if !registry.has_factory("trainable_lemmatizer") {
        register_edit_tree_lemmatizer_factory(registry)?;
    }
    if !registry.has_factory("parser") || !registry.has_factory("beam_parser") {
        register_parser_factories(registry)?;
    }
    if !registry.has_factory("ner") || !registry.has_factory("beam_ner") {
        register_ner_factories(registry)?;
    }
    if !registry.has_factory("entity_linker") {
        register_entity_linker_factory(registry)?;
    }
    Ok(())
}

/// Construct a [`FactoryRegistry`] pre-populated with all 21 built-in rule and neural factories (`DQ-157`).
pub fn builtin_factory_registry() -> Result<FactoryRegistry> {
    let mut registry = FactoryRegistry::new();
    register_builtin_factories(&mut registry)?;
    Ok(registry)
}
