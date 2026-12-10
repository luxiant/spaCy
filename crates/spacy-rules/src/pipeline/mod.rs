//! Layer 6 non-neural rule pipeline components, Layer 4 pipeline re-exports,
//! and built-in rule factory registration (`DQ-98`~`DQ-105`).

pub mod attribute_ruler;
pub mod entity_ruler;
pub mod functions;
pub mod lemmatizer;
pub mod sentencizer;
pub mod span_ruler;

use spacy_infra::error::Result;

pub use spacy_language::pipeline::*;

pub use attribute_ruler::{
    AttributeRuler, AttributeRulerRule, attribute_ruler_factory_meta,
    register_attribute_ruler_factory,
};
pub use entity_ruler::{
    DEFAULT_ENT_ID_SEP, EntityRuler, EntityRulerOptions, EntityRulerPattern, RulerPattern,
    entity_ruler_factory_meta, register_entity_ruler_factory,
};
pub use functions::{
    DEFAULT_SUBTOK_LABEL, MergeEntities, MergeSubtokens, merge_entities,
    merge_entities_factory_meta, merge_subtokens, merge_subtokens_factory_meta,
    register_function_factories,
};
pub use lemmatizer::{
    Lemmatizer, LemmatizerLangRules, LemmatizerMode, lemmatizer_factory_meta,
    register_lemmatizer_factory,
};
pub use sentencizer::{
    DEFAULT_PUNCT_CHARS, Sentencizer, register_sentencizer_factory, sentencizer_factory_meta,
};
pub use span_ruler::{
    CustomSpanFilterFn, DEFAULT_SPANS_KEY, FIRST_LONGEST_SPANS_FILTER,
    PRIORITIZE_EXISTING_ENTS_FILTER, PRIORITIZE_NEW_ENTS_FILTER, SpanFilterPolicy, SpanRuler,
    SpanRulerOptions, SpanRulerPattern, register_span_ruler_factory, span_ruler_factory_meta,
};

// DD:DQ-98 — Re-export spacy_language::pipeline and register all 7 built-in rule pipeline factories explicitly without global singletons.

/// Register all 7 built-in non-neural rule pipeline component factories into `registry`:
/// `"sentencizer"`, `"merge_entities"`, `"merge_subtokens"`, `"entity_ruler"`,
/// `"attribute_ruler"`, `"span_ruler"`, and `"lemmatizer"`.
pub fn register_builtin_factories(registry: &mut FactoryRegistry) -> Result<()> {
    if !registry.has_factory("sentencizer") {
        register_sentencizer_factory(registry)?;
    }
    if !registry.has_factory("merge_entities") || !registry.has_factory("merge_subtokens") {
        register_function_factories(registry)?;
    }
    if !registry.has_factory("entity_ruler") {
        register_entity_ruler_factory(registry)?;
    }
    if !registry.has_factory("attribute_ruler") {
        register_attribute_ruler_factory(registry)?;
    }
    if !registry.has_factory("span_ruler") {
        register_span_ruler_factory(registry)?;
    }
    if !registry.has_factory("lemmatizer") {
        register_lemmatizer_factory(registry)?;
    }
    Ok(())
}

/// Construct a [`FactoryRegistry`] pre-populated with all 7 built-in rule pipeline factories.
pub fn builtin_factory_registry() -> Result<FactoryRegistry> {
    let mut registry = FactoryRegistry::new();
    register_builtin_factories(&mut registry)?;
    Ok(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use spacy_core::vocab::Vocab;
    use spacy_infra::config::{Config, ConfigSection, ConfigValue};

    #[test]
    fn builtin_factory_registry_contains_all_7_rule_factories_and_dispatches_en_lemmatizer() {
        let reg = builtin_factory_registry().unwrap();
        assert_eq!(
            reg.factory_names(),
            vec![
                "attribute_ruler",
                "entity_ruler",
                "lemmatizer",
                "merge_entities",
                "merge_subtokens",
                "sentencizer",
                "span_ruler",
            ]
        );

        let vocab = Arc::new(Vocab::new());
        let empty_cfg = ConfigSection::new();
        let nlp_cfg = Config::new();

        // English lemmatizer defaults to mode = "rule" and English lang_rules.
        let (en_pipe, _, _) = reg
            .create_pipe(
                "lemmatizer",
                "lemmatizer",
                &vocab,
                "en",
                &empty_cfg,
                &nlp_cfg,
            )
            .unwrap();
        let en_lem = en_pipe.as_any().downcast_ref::<Lemmatizer>().unwrap();
        assert_eq!(en_lem.mode(), LemmatizerMode::Rule);
        assert_eq!(en_lem.lang_rules(), LemmatizerLangRules::English);
        assert_eq!(
            en_lem.cfg().unwrap().get("mode"),
            Some(&ConfigValue::String(String::from("rule")))
        );

        // Non-English lemmatizer defaults to mode = "lookup" and Default lang_rules.
        let (xx_pipe, _, _) = reg
            .create_pipe(
                "lemmatizer",
                "lemmatizer",
                &vocab,
                "xx",
                &empty_cfg,
                &nlp_cfg,
            )
            .unwrap();
        let xx_lem = xx_pipe.as_any().downcast_ref::<Lemmatizer>().unwrap();
        assert_eq!(xx_lem.mode(), LemmatizerMode::Lookup);
        assert_eq!(xx_lem.lang_rules(), LemmatizerLangRules::Default);
        assert_eq!(
            xx_lem.cfg().unwrap().get("mode"),
            Some(&ConfigValue::String(String::from("lookup")))
        );

        // Explicit mode override on English still uses English lang_rules.
        let mut lookup_override = ConfigSection::new();
        lookup_override.insert("mode", ConfigValue::String(String::from("lookup")));
        let (en_lookup_pipe, _, _) = reg
            .create_pipe(
                "lemmatizer",
                "lemmatizer",
                &vocab,
                "en",
                &lookup_override,
                &nlp_cfg,
            )
            .unwrap();
        let en_lookup = en_lookup_pipe
            .as_any()
            .downcast_ref::<Lemmatizer>()
            .unwrap();
        assert_eq!(en_lookup.mode(), LemmatizerMode::Lookup);
        assert_eq!(en_lookup.lang_rules(), LemmatizerLangRules::English);

        // SpanRuler factory default_config sets overwrite = true.
        let (sr_pipe, _, _) = reg
            .create_pipe(
                "span_ruler",
                "span_ruler",
                &vocab,
                "en",
                &empty_cfg,
                &nlp_cfg,
            )
            .unwrap();
        let sr = sr_pipe.as_any().downcast_ref::<SpanRuler>().unwrap();
        assert!(sr.overwrite());
    }
}
