//! Unified Layer 6 ML utility surface uniting `spacy_rules::util` helpers with
//! `spacy_ml` integrated config and disk loaders (`DQ-139`).

use std::path::Path;
use std::sync::Arc;

use spacy_infra::config::Config;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};

// DD:DQ-139 — Route load_model_from_config and load_model_from_path through spacy_ml built-in languages, 16 factories, ML registry hub, and listener wiring.

pub use spacy_rules::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, LANG_ALIASES, ensure_path,
    filter_match_spans, filter_spans, from_bytes_map, from_disk_dir, load_config,
    load_config_from_str, resolve_lang_alias, to_bytes_map, to_disk_dir,
};

/// Look up a built-in [`LanguageSpec`] (`"xx"`, `"en"`, and their aliases in [`LANG_ALIASES`]).
pub fn get_lang_class(lang: &str) -> Result<Arc<dyn LanguageSpec>> {
    spacy_rules::util::get_lang_class(lang)
}

/// Look up a [`LanguageSpec`] from an explicit [`LanguageRegistry`] with alias resolution.
pub fn get_lang_class_from_registry(
    registry: &LanguageRegistry,
    lang: &str,
) -> Result<Arc<dyn LanguageSpec>> {
    spacy_rules::util::get_lang_class_from_registry(registry, lang)
}

/// Assemble a [`Language`] pipeline from `config` using built-in `spacy-ml` languages,
/// all 16 factories, `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners`.
pub fn load_model_from_config(config: &Config, options: FromConfigOptions<'_>) -> Result<Language> {
    crate::from_config_with_options(config, options)
}

/// Load a [`Language`] pipeline from a local directory path using built-in `spacy-ml` languages,
/// all 16 factories, `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners`.
pub fn load_model_from_path(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    crate::load_from_disk_with_options(path, options)
}
