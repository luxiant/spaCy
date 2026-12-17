//! Language orchestrator, rule-based [`Tokenizer`], polymorphic [`DocTokenizer`]
//! boundary, [`Pipe`] trait, [`FactoryRegistry`], pipeline analysis, and
//! parallel streaming execution for `spacy-resf`.
//!
//! Enforces a unidirectional dependency boundary (`spacy-language -> spacy-core -> spacy-infra`)
//! and isolates `tracing` and `fancy-regex` behind opaque wrappers.
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_language::{PipeOptions, blank};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let nlp = blank("xx")?;
//! let doc = nlp.call("Hello, Rust!")?;
//! assert_eq!(doc.text(), "Hello, Rust!");
//! assert_eq!(doc.len(), 4);
//!
//! let docs = nlp
//!     .pipe_with_options(["First text.", "Second text."], PipeOptions::new().with_n_process(2))
//!     .collect::<spacy_infra::error::Result<Vec<_>>>()?;
//! assert_eq!(docs.len(), 2);
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`defaults`] | Language-neutral defaults, regex builders, and base normalization tables |
//! | [`lang`] | [`LanguageRegistry`] and built-in multilingual [`XxLanguage`] |
//! | [`tokenizer`] | Non-destructive [`Tokenizer`], [`DocTokenizer`] trait, and opaque regex matchers |
//! | [`pipeline`] | [`Pipe`] trait, [`FactoryMeta`], [`FactoryRegistry`], and [`FunctionPipe`] |
//! | [`language`] | [`Language`] orchestrator, scoped pipe selection, streaming, and disk serialization |
//! | [`pipe_analysis`] | Static attribute requirement/assignment validation ([`analyze_pipes`]) |
//! | [`util`] | Config/path helpers and model assembly utilities |

#![deny(unsafe_code)]

// DD:DQ-58 — Enforce unidirectional dependency boundary (spacy-language -> spacy-core -> spacy-infra) under #![deny(unsafe_code)].
// DD:DQ-59 — Integrate tracing facade internally without exposing tracing types in the public API.
// DD:DQ-60 — Re-export LanguageDefaults and LanguageSpec at crate root.
// DD:DQ-61 — Expose language-neutral defaults and built-in multilingual language xx.
// DD:DQ-62 — Re-export LanguageRegistry and builtin_language_spec from spacy_language::lang.
// DD:DQ-63 — Isolate fancy-regex behind opaque matcher wrappers in spacy_language::tokenizer.
// DD:DQ-82 — Provide blank and blank_with_options unified over Language::from_config_with_options.
// DD:DQ-83 — Defer package-based spacy::load to the ML arc while exposing local directory restoration.

pub mod defaults;
pub(crate) mod diag;
pub mod lang;
pub mod language;
pub mod pipe_analysis;
pub mod pipeline;
pub mod tokenizer;
pub mod util;

use std::sync::Arc;

use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;

pub use defaults::{
    BASE_NORMS, DEFAULT_CONFIG_STR, LanguageDefaults, LanguageSpec, base_exceptions,
    compile_infix_regex, compile_prefix_regex, compile_suffix_regex, default_config,
    tokenizer_infixes, tokenizer_prefixes, tokenizer_suffixes, url_pattern,
};
pub use lang::{LanguageRegistry, XxLanguage, builtin_language_spec};
pub use language::{
    AddPipeOptions, BeforeCreationCallback, DEFAULT_BATCH_SIZE, DEFAULT_MAX_LENGTH,
    DocTokenizerFactory, ErrorHandler, FromConfigOptions, Language, LanguageCallback, LanguageMeta,
    PipeIter, PipeOptions, PipePosition, PipeTarget, PipeTuplesIter, TokenizerFactory,
    VectorsFactory, VectorsMetaInfo,
};
pub use pipe_analysis::{
    AttrAnalysis, DOC_ATTRS, PipeAnalysisReport, PipeSummary, TOKEN_ATTRS, analyze_pipes,
    dot_to_dict, validate_attrs,
};
pub use pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, FunctionPipe, Pipe};
pub use tokenizer::{
    DEFAULT_MAX_CACHE_SIZE, DocTokenizer, FindIterMatcher, SearchMatcher, SpecialCaseToken,
    Tokenizer,
};

/// Options configuring [`blank_with_options`].
#[derive(Debug, Default)]
pub struct BlankOptions<'a> {
    /// Optional pre-existing shared [`Vocab`] (`E150` if language conflicts).
    pub vocab: Option<Arc<Vocab>>,
    /// Optional partial or full [`Config`] merged onto language defaults (`E958` if `[nlp] lang` conflicts).
    pub config: Option<Config>,
    /// Optional [`LanguageMeta`] overrides.
    pub meta: Option<LanguageMeta>,
    /// Optional custom [`LanguageRegistry`] for resolving non-built-in language codes.
    pub lang_registry: Option<&'a LanguageRegistry>,
    /// Optional custom [`FactoryRegistry`] attached to the created [`Language`].
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional [`RegistryHub`] for resolving custom `@tokenizers` and `[nlp]` `@callbacks`.
    pub registry_hub: Option<&'a RegistryHub>,
}

impl<'a> BlankOptions<'a> {
    /// Create empty default [`BlankOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Create a blank [`Language`] pipeline for the built-in language code `lang` (e.g., `"xx"`).
///
/// Mirrors `spacy.blank(lang)` and delegates through [`blank_with_options`] ->
/// [`Language::from_config_with_options`].
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Create a blank [`Language`] pipeline for `lang` with explicit [`BlankOptions`].
///
/// Merges `options.config` onto `LanguageSpec::defaults().config`, rejects conflicting
/// `[nlp] lang` values with `E958`, and delegates through [`Language::from_config_with_options`].
pub fn blank_with_options(lang: &str, options: BlankOptions<'_>) -> Result<Language> {
    let spec = match options.lang_registry {
        Some(reg) => reg.get(lang)?,
        None => builtin_language_spec(lang)?,
    };
    let defaults = spec.defaults();

    let mut effective_cfg = match options.config {
        Some(user_cfg) => {
            if let Ok(ConfigValue::String(cfg_lang)) = user_cfg.get_value("nlp.lang")
                && !cfg_lang.is_empty()
                && cfg_lang != spec.lang_code()
            {
                return Err(SpacyError::domain(
                    "E958",
                    format!(
                        "Language code defined in config ({cfg_lang}) does not match language code of requested blank language '{}'.",
                        spec.lang_code()
                    ),
                ));
            }
            defaults.config.merge(&user_cfg)?
        }
        None => defaults.config,
    };

    if !matches!(
        effective_cfg.root().get("nlp"),
        Some(ConfigValue::Section(_))
    ) {
        effective_cfg
            .root_mut()
            .insert("nlp", ConfigValue::Section(ConfigSection::new()));
    }
    if let Some(ConfigValue::Section(nlp_sec)) = effective_cfg.root_mut().get_mut("nlp") {
        nlp_sec.insert("lang", ConfigValue::String(spec.lang_code().to_string()));
    }

    Language::from_config_with_options(
        &effective_cfg,
        FromConfigOptions {
            vocab: options.vocab,
            meta: options.meta,
            lang_registry: options.lang_registry,
            factory_registry: options.factory_registry,
            registry_hub: options.registry_hub,
            ..FromConfigOptions::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::underscore::ExtValue;
    use spacy_core::vocab::VocabOptions;

    struct CustomTestLang;

    impl LanguageSpec for CustomTestLang {
        fn lang_code(&self) -> &str {
            "tl"
        }

        fn defaults(&self) -> LanguageDefaults {
            let mut d = LanguageDefaults::base();
            d.lang = String::from("tl");
            d.stop_words.insert(String::from("stopme"));
            d
        }
    }

    #[test]
    fn blank_creates_xx_pipeline_and_rejects_unknown_language_with_e048() {
        let nlp = blank("xx").unwrap();
        assert_eq!(nlp.lang(), "xx");
        assert_eq!(nlp.meta().lang, "xx");
        assert_eq!(nlp.meta().name, "pipeline");
        assert_eq!(
            nlp.config().get_value("training.dropout").unwrap(),
            &ConfigValue::Float(0.1)
        );
        let doc = nlp.call("Hello, world!").unwrap();
        assert_eq!(doc.text(), "Hello, world!");
        assert_eq!(doc.len(), 4);

        assert_eq!(blank("zz").unwrap_err().code(), Some("E048"));
    }

    #[test]
    fn blank_with_options_supports_custom_config_meta_vocab_registry_and_detects_e958() {
        let mut lang_reg = LanguageRegistry::with_builtins();
        lang_reg.register(Arc::new(CustomTestLang)).unwrap();

        let user_cfg = Config::from_str("[training]\ndropout = 0.25\n").unwrap();
        let mut user_meta = LanguageMeta {
            name: String::from("custom_tl_pipe"),
            ..LanguageMeta::default()
        };
        user_meta.extra.insert(
            String::from("origin"),
            ExtValue::String(String::from("test")),
        );

        let vocab = Arc::new(Vocab::with_options(VocabOptions {
            lang: String::from("tl"),
            ..VocabOptions::default()
        }));

        let nlp = blank_with_options(
            "tl",
            BlankOptions {
                vocab: Some(Arc::clone(&vocab)),
                config: Some(user_cfg),
                meta: Some(user_meta),
                lang_registry: Some(&lang_reg),
                ..BlankOptions::default()
            },
        )
        .unwrap();

        assert_eq!(nlp.lang(), "tl");
        assert!(Arc::ptr_eq(nlp.vocab(), &vocab));
        assert_eq!(nlp.meta().name, "custom_tl_pipe");
        assert_eq!(
            nlp.meta().extra.get("origin"),
            Some(&ExtValue::String(String::from("test")))
        );
        assert_eq!(
            nlp.config().get_value("training.dropout").unwrap(),
            &ConfigValue::Float(0.25)
        );

        // Conflicting [nlp] lang in user config -> E958.
        let bad_cfg = Config::from_str("[nlp]\nlang = \"en\"\n").unwrap();
        assert_eq!(
            blank_with_options(
                "xx",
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
}
