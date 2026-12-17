//! Rule-based matching engines, knowledge bases, non-neural pipeline components,
//! external lookup loaders, and built-in English language rules for `spacy-resf`.
//!
//! # Quick Start
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy_language::AddPipeOptions;
//! use spacy_rules::{Matcher, TokenPattern, blank};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let mut nlp = blank("en")?;
//! nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
//!
//! let doc = nlp.call("Hello world. Rust parses text.")?;
//! assert_eq!(doc.sents()?.len(), 2);
//!
//! let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
//! matcher.add("GREETING", vec![vec![TokenPattern::new().with_lower("hello")]])?;
//! let matches = matcher.call(&doc)?;
//! assert_eq!(matches.len(), 1);
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`matcher`] | [`Matcher`], [`PhraseMatcher`], [`DependencyMatcher`], [`levenshtein()`], and [`filter_spans`] |
//! | [`kb`] | [`KnowledgeBase`] trait, [`InMemoryLookupKB`], and [`Candidate`] generators |
//! | [`pipeline`] | [`Sentencizer`], [`EntityRuler`], [`AttributeRuler`], [`SpanRuler`], [`Lemmatizer`], [`MergeEntities`], and [`MergeSubtokens`] |
//! | [`lang`] | [`EnLanguage`], [`LANG_ALIASES`], and built-in language registry helpers |
//! | [`lookups`] | External lookup table directory and file loaders |
//! | [`util`] | Config and pipeline assembly helpers wired to built-in rule factories |

#![deny(unsafe_code)]

pub(crate) mod diag;
pub mod kb;
pub mod lang;
pub mod lookups;
pub mod matcher;
pub mod pipeline;
pub mod util;

use std::path::Path;

use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::BlankOptions;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};

// DD:DQ-85 — Enforce #![deny(unsafe_code)] and unidirectional dependency spacy-rules -> spacy-language -> spacy-core -> spacy-infra.
// DD:DQ-96 — Re-export Layer 5 matcher, kb, and unified util surfaces from spacy-rules root.
// DD:DQ-98 — Re-export Layer 6 non-neural rule pipeline components and built-in factory registries.
// DD:DQ-109 — Provide global-singleton-free blank, from_config, and load_from_disk injecting built-in languages, aliases, and rule factories by default.

pub use kb::{
    Candidate, InMemoryLookupKB, KnowledgeBase, PRIOR_PROB_SUM_TOLERANCE, get_candidates,
    get_candidates_batch,
};
pub use lang::{
    EnLanguage, LANG_ALIASES, LanguageRegistry as RulesLanguageRegistry, XxLanguage,
    builtin_language_registry, builtin_language_spec, get_lang_spec_from_registry,
    register_builtin_languages, resolve_lang_alias,
};
pub use lookups::{load_lookups_from_dir, load_table_from_file, validate_lemmatizer_lookups};
pub use matcher::{
    AttrMatcher, CompareOp, CompiledRegex, DepMatch, DepMatchCallback, DepPatternNode, DepRelOp,
    DependencyMatcher, ExtMatcher, GreedyMode, Match, MatchCallback, MatchOptions, Matcher,
    PatternOp, PatternScalar, PhraseMatchCallback, PhraseMatcher, TokenPattern, filter_match_spans,
    filter_spans, levenshtein, levenshtein_compare, parse_dep_pattern_from_ext_value,
    parse_dep_pattern_from_json, parse_token_pattern_from_ext_value, parse_token_pattern_from_json,
    parse_token_patterns_from_ext_value, parse_token_patterns_from_json,
    token_pattern_to_ext_value, token_patterns_to_ext_value, token_patterns_to_json,
};
pub use pipeline::{
    AttributeRuler, AttributeRulerRule, CustomSpanFilterFn, DEFAULT_ENT_ID_SEP,
    DEFAULT_PUNCT_CHARS, DEFAULT_SPANS_KEY, DEFAULT_SUBTOK_LABEL, EntityRuler, EntityRulerOptions,
    EntityRulerPattern, FIRST_LONGEST_SPANS_FILTER, Lemmatizer, LemmatizerLangRules,
    LemmatizerMode, MergeEntities, MergeSubtokens, PRIORITIZE_EXISTING_ENTS_FILTER,
    PRIORITIZE_NEW_ENTS_FILTER, RulerPattern, Sentencizer, SpanFilterPolicy, SpanRuler,
    SpanRulerOptions, SpanRulerPattern, builtin_factory_registry, merge_entities, merge_subtokens,
    register_builtin_factories,
};

fn resolve_lang_for_registry(lang: &str, registry: &LanguageRegistry) -> String {
    if registry.contains(lang) {
        lang.to_string()
    } else {
        lang::resolve_lang_alias(lang).to_string()
    }
}

/// Create a blank [`Language`] pipeline for `lang` (supporting `"xx"`, `"en"`, and [`LANG_ALIASES`])
/// with all 7 built-in non-neural rule component factories pre-registered.
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Create a blank [`Language`] pipeline for `lang` with explicit [`BlankOptions`].
///
/// Respects caller-supplied `options.lang_registry` and `options.factory_registry`; injects
/// [`builtin_language_registry`] and [`builtin_factory_registry`] only when omitted (`None`).
/// Resolves unregistered [`LANG_ALIASES`] while preserving `E958` when the requested language
/// conflicts with `options.config`'s `[nlp] lang`.
pub fn blank_with_options(lang: &str, mut options: BlankOptions<'_>) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in blank_with_options",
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
                "missing factory registry in blank_with_options",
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
            registry_hub: options.registry_hub,
        },
    )
}

/// Assemble a [`Language`] pipeline from `config` with built-in `spacy-rules` languages,
/// aliases, and all 7 rule factories enabled by default.
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`].
///
/// Respects caller-supplied `options.lang_registry` and `options.factory_registry`; injects
/// built-in registries only when omitted (`None`), and resolves unregistered [`LANG_ALIASES`]
/// found in `[nlp] lang` or `overrides["nlp.lang"]`.
pub fn from_config_with_options(
    config: &Config,
    mut options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in from_config_with_options",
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
                "missing factory registry in from_config_with_options",
            )));
        }
    };

    let mut normalized_cfg: Option<Config> = None;
    if let Some(ConfigValue::String(ov_lang)) = options.overrides.get("nlp.lang")
        && !ov_lang.is_empty()
    {
        let resolved = resolve_lang_for_registry(ov_lang, effective_lang_reg);
        if resolved != *ov_lang {
            options
                .overrides
                .insert(String::from("nlp.lang"), ConfigValue::String(resolved));
        }
    } else if let Ok(ConfigValue::String(cfg_lang)) = config.get_value("nlp.lang")
        && !cfg_lang.is_empty()
    {
        let resolved = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
        if resolved != *cfg_lang {
            let mut cloned = config.clone();
            if let Some(ConfigValue::Section(nlp_sec)) = cloned.root_mut().get_mut("nlp") {
                nlp_sec.insert("lang", ConfigValue::String(resolved));
            }
            normalized_cfg = Some(cloned);
        }
    }

    let cfg_ref = normalized_cfg.as_ref().unwrap_or(config);
    Language::from_config_with_options(
        cfg_ref,
        FromConfigOptions {
            vocab: options.vocab,
            disable: options.disable,
            enable: options.enable,
            exclude: options.exclude,
            meta: options.meta,
            overrides: options.overrides,
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: options.registry_hub,
        },
    )
}

/// Load a [`Language`] pipeline from a local directory using built-in `spacy-rules`
/// languages, aliases, and rule factories.
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from a local directory with explicit [`FromConfigOptions`].
///
/// Injects built-in language and factory registries only when omitted (`None`), and resolves
/// unregistered [`LANG_ALIASES`] in `overrides["nlp.lang"]` or the on-disk `config.cfg`.
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    mut options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in load_from_disk_with_options",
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
                "missing factory registry in load_from_disk_with_options",
            )));
        }
    };

    if let Some(ConfigValue::String(ov_lang)) = options.overrides.get("nlp.lang")
        && !ov_lang.is_empty()
    {
        let resolved = resolve_lang_for_registry(ov_lang, effective_lang_reg);
        if resolved != *ov_lang {
            options
                .overrides
                .insert(String::from("nlp.lang"), ConfigValue::String(resolved));
        }
    } else {
        let cfg_path = util::ensure_path(path.as_ref()).join("config.cfg");
        if cfg_path.is_file()
            && let Ok(disk_cfg) = Config::from_file(&cfg_path)
            && let Ok(ConfigValue::String(cfg_lang)) = disk_cfg.get_value("nlp.lang")
            && !cfg_lang.is_empty()
        {
            let resolved = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
            if resolved != *cfg_lang {
                options
                    .overrides
                    .insert(String::from("nlp.lang"), ConfigValue::String(resolved));
            }
        }
    }

    Language::load_from_disk(
        path,
        FromConfigOptions {
            vocab: options.vocab,
            disable: options.disable,
            enable: options.enable,
            exclude: options.exclude,
            meta: options.meta,
            overrides: options.overrides,
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: options.registry_hub,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_core::lookups::LookupValue;
    use spacy_language::defaults::{LanguageDefaults, LanguageSpec};
    use spacy_language::language::AddPipeOptions;
    use spacy_language::pipeline::FactoryRegistry;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct OnlyCustomLang;

    impl LanguageSpec for OnlyCustomLang {
        fn lang_code(&self) -> &str {
            "zz"
        }

        fn defaults(&self) -> LanguageDefaults {
            let mut d = LanguageDefaults::base();
            d.lang = String::from("zz");
            d
        }
    }

    #[test]
    fn blank_supports_en_xx_aliases_and_all_7_builtin_rule_pipes() {
        let mut nlp_en = blank("en").unwrap();
        assert_eq!(nlp_en.lang(), "en");
        for factory in [
            "sentencizer",
            "entity_ruler",
            "span_ruler",
            "attribute_ruler",
            "lemmatizer",
            "merge_entities",
            "merge_subtokens",
        ] {
            nlp_en.add_pipe(factory, AddPipeOptions::new()).unwrap();
        }
        assert_eq!(nlp_en.pipe_names().len(), 7);

        let nlp_xx = blank("xx").unwrap();
        assert_eq!(nlp_xx.lang(), "xx");

        let nlp_mul = blank("mul").unwrap();
        assert_eq!(nlp_mul.lang(), "xx");

        let nlp_eng = blank("eng").unwrap();
        assert_eq!(nlp_eng.lang(), "en");

        // Alias matching user config passes, while mismatched lang returns E958.
        let matching_cfg = Config::from_str("[nlp]\nlang = \"mul\"\n").unwrap();
        assert_eq!(
            blank_with_options(
                "xx",
                BlankOptions {
                    config: Some(matching_cfg),
                    ..BlankOptions::default()
                }
            )
            .unwrap()
            .lang(),
            "xx"
        );
        let bad_cfg = Config::from_str("[nlp]\nlang = \"en\"\n").unwrap();
        assert_eq!(
            blank_with_options(
                "mul",
                BlankOptions {
                    config: Some(bad_cfg),
                    ..BlankOptions::default()
                }
            )
            .unwrap_err()
            .code(),
            Some("E958")
        );
    }

    #[test]
    fn from_config_disk_roundtrip_and_caller_registry_respect() {
        let cfg = Config::from_str(
            r#"
[nlp]
lang = "eng"
pipeline = ["sentencizer", "entity_ruler", "lemmatizer", "merge_entities"]

[components]

[components.sentencizer]
factory = "sentencizer"

[components.entity_ruler]
factory = "entity_ruler"
overwrite_ents = true

[components.lemmatizer]
factory = "lemmatizer"
mode = "lookup"

[components.merge_entities]
factory = "merge_entities"
"#,
        )
        .unwrap();

        let mut nlp = from_config(&cfg).unwrap();
        assert_eq!(nlp.lang(), "en");

        // Populate EntityRuler and Lemmatizer lookups before disk roundtrip.
        nlp.get_pipe_mut("entity_ruler")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<EntityRuler>()
            .unwrap()
            .add_patterns(vec![EntityRulerPattern::phrase("ORG", "Apple Inc.")])
            .unwrap();
        nlp.get_pipe_mut("lemmatizer")
            .unwrap()
            .as_any_mut()
            .downcast_mut::<Lemmatizer>()
            .unwrap()
            .lookups_mut()
            .add_table("lemma_lookup")
            .unwrap()
            .set("opened", LookupValue::String(String::from("open")));

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("spacy_rules_disk_rt_{}_{id}", std::process::id()));
        if dir.exists() {
            let _ = fs::remove_dir_all(&dir);
        }
        nlp.to_disk(&dir, &[]).unwrap();

        let restored = load_from_disk(&dir).unwrap();
        let restored_via_util =
            util::load_model_from_path(&dir, FromConfigOptions::default()).unwrap();
        let doc1 = restored.call("Apple Inc. opened. Hi!").unwrap();
        let doc2 = restored_via_util.call("Apple Inc. opened. Hi!").unwrap();
        assert_eq!(doc1.text(), doc2.text());
        assert_eq!(doc1.sents().unwrap().len(), 2);
        assert_eq!(doc1.get(0).unwrap().text(), "Apple Inc.");
        assert_eq!(doc1.get(1).unwrap().lemma_().unwrap().as_ref(), "open");

        let _ = fs::remove_dir_all(&dir);

        // Caller-supplied custom registries are respected and NOT overwritten by builtins.
        let mut custom_langs = LanguageRegistry::new();
        custom_langs.register(Arc::new(OnlyCustomLang)).unwrap();
        let empty_factories = FactoryRegistry::new();

        let mut custom_nlp = blank_with_options(
            "zz",
            BlankOptions {
                lang_registry: Some(&custom_langs),
                factory_registry: Some(&empty_factories),
                ..BlankOptions::default()
            },
        )
        .unwrap();
        assert_eq!(custom_nlp.lang(), "zz");
        assert_eq!(
            custom_nlp
                .add_pipe("sentencizer", AddPipeOptions::new())
                .err()
                .unwrap()
                .code(),
            Some("E002")
        );
        assert_eq!(
            blank_with_options(
                "en",
                BlankOptions {
                    lang_registry: Some(&custom_langs),
                    ..BlankOptions::default()
                }
            )
            .unwrap_err()
            .code(),
            Some("E048")
        );
    }
}
