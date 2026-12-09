//! Layer 4 language defaults, registry, and non-destructive tokenizer for the Rust port of spaCy.
//!
//! Enforces unidirectional dependency boundaries (`spacy-language -> spacy-core -> spacy-infra`)
//! and isolates external dependencies (`tracing`, `fancy-regex`) behind opaque wrappers.

#![deny(unsafe_code)]

// DD:DQ-58 — Enforce unidirectional dependency boundary (spacy-language -> spacy-core -> spacy-infra) under #![deny(unsafe_code)].
// DD:DQ-59 — Integrate tracing facade internally without exposing tracing types in the public API.
// DD:DQ-60 — Re-export LanguageDefaults and LanguageSpec at crate root.
// DD:DQ-61 — Expose language-neutral defaults and built-in multilingual language xx.
// DD:DQ-62 — Re-export LanguageRegistry and builtin_language_spec from spacy_language::lang.
// DD:DQ-63 — Isolate fancy-regex behind opaque matcher wrappers in spacy_language::tokenizer.

pub mod defaults;
pub(crate) mod diag;
pub mod lang;
pub mod tokenizer;

pub use defaults::{
    BASE_NORMS, DEFAULT_CONFIG_STR, LanguageDefaults, LanguageSpec, base_exceptions,
    compile_infix_regex, compile_prefix_regex, compile_suffix_regex, default_config,
    tokenizer_infixes, tokenizer_prefixes, tokenizer_suffixes, url_pattern,
};
pub use lang::{LanguageRegistry, XxLanguage, builtin_language_spec};
pub use tokenizer::{
    DEFAULT_MAX_CACHE_SIZE, FindIterMatcher, SearchMatcher, SpecialCaseToken, Tokenizer,
};
