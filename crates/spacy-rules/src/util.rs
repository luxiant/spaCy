//! Layer 5–6 unified utility surface uniting `spacy_core::util` serialization helpers,
//! `spacy_language::util` config loaders, Layer 5 `filter_spans`/`filter_match_spans`,
//! `LANG_ALIASES`/`resolve_lang_alias`, and built-in language/factory integrated loaders
//! (`DQ-96`, `DQ-107`, `DQ-109`).

use std::path::Path;
use std::sync::Arc;

use spacy_infra::config::Config;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};

// DD:DQ-96 — Re-export low-level util helpers alongside filter_spans and filter_match_spans.
// DD:DQ-107 — Re-export LANG_ALIASES and resolve_lang_alias under spacy_rules::util.
// DD:DQ-109 — Route get_lang_class*, load_model_from_config, and load_model_from_path through spacy_rules built-in languages and rule factories.

pub use crate::lang::{LANG_ALIASES, resolve_lang_alias};
pub use crate::matcher::{filter_match_spans, filter_spans};
pub use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, ensure_path, from_bytes_map, from_disk_dir,
    to_bytes_map, to_disk_dir,
};
pub use spacy_language::util::{load_config, load_config_from_str};

/// Look up a built-in [`LanguageSpec`] (`"xx"`, `"en"`, and their aliases in [`LANG_ALIASES`]).
///
/// Returns [`spacy_infra::error::SpacyError::Domain`] (`E048`) when unregistered.
pub fn get_lang_class(lang: &str) -> Result<Arc<dyn LanguageSpec>> {
    crate::lang::builtin_language_spec(lang)
}

/// Look up a [`LanguageSpec`] from an explicit [`LanguageRegistry`], checking exact `lang`
/// before applying [`resolve_lang_alias`] (`E048` if absent).
pub fn get_lang_class_from_registry(
    registry: &LanguageRegistry,
    lang: &str,
) -> Result<Arc<dyn LanguageSpec>> {
    crate::lang::get_lang_spec_from_registry(registry, lang)
}

/// Assemble a [`Language`] pipeline from `config` using built-in `spacy-rules` languages,
/// aliases, and rule factories when `options` does not supply custom registries.
pub fn load_model_from_config(config: &Config, options: FromConfigOptions<'_>) -> Result<Language> {
    crate::from_config_with_options(config, options)
}

/// Load a [`Language`] pipeline from a local directory path (`E052`, `E053`, `E054`) using
/// built-in `spacy-rules` languages, aliases, and rule factories when `options` does not
/// supply custom registries.
pub fn load_model_from_path(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    crate::load_from_disk_with_options(path, options)
}
