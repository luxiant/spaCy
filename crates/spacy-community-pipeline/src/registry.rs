//! Explicit, global-singleton-free [`LanguageRegistry`] and [`RegistryHub`]
//! injection helpers for community multilingual pipelines.

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;

// DD:DQ-3 — Isolate morpheme_segmentation types and errors completely behind SpacyError and core registries.
// DD:DQ-21 — Reject mutable global singletons in favor of caller-owned LanguageRegistry and RegistryHub injection.
// DD:DQ-236 — Keep satellite registry builders strictly unidirectional onto core crates.
// DD:DQ-373 — Expose explicit register_community_* and community_*_registry* builders with SpacyError::Config when segmenter is disabled.

/// Canonical `@tokenizers` factory identifier used in community `config.cfg` files
/// for Archetype B, C, and D morphological segmenters.
pub const SEGMENTER_TOKENIZER_FACTORY_NAME: &str = "morpheme_segmentation.SegmenterTokenizer.v1";

/// Sorted ISO language codes of all 13 target community languages (`community-mirrored` + `community-cleanroom`).
pub const COMMUNITY_TARGET_LANGUAGES: &[&str] = &[
    "ar", "bg", "cs", "fa", "hu", "id", "la", "sk", "th", "tl", "tr", "ur", "vi",
];

#[cfg(feature = "segmenter")]
const ENABLED_COMMUNITY_LANGUAGES: &[&str] = &[
    #[cfg(any(feature = "lang-ar", feature = "all-segmenter-languages"))]
    "ar",
    #[cfg(any(feature = "lang-bg", feature = "all-segmenter-languages"))]
    "bg",
    #[cfg(any(feature = "lang-cs", feature = "all-segmenter-languages"))]
    "cs",
    #[cfg(any(feature = "lang-fa", feature = "all-segmenter-languages"))]
    "fa",
    #[cfg(any(feature = "lang-hu", feature = "all-segmenter-languages"))]
    "hu",
    #[cfg(any(feature = "lang-id", feature = "all-segmenter-languages"))]
    "id",
    #[cfg(any(feature = "lang-la", feature = "all-segmenter-languages"))]
    "la",
    #[cfg(any(feature = "lang-sk", feature = "all-segmenter-languages"))]
    "sk",
    #[cfg(any(feature = "lang-th", feature = "all-segmenter-languages"))]
    "th",
    #[cfg(any(feature = "lang-tl", feature = "all-segmenter-languages"))]
    "tl",
    #[cfg(any(feature = "lang-tr", feature = "all-segmenter-languages"))]
    "tr",
    #[cfg(any(feature = "lang-ur", feature = "all-segmenter-languages"))]
    "ur",
    #[cfg(any(feature = "lang-vi", feature = "all-segmenter-languages"))]
    "vi",
];

#[cfg(not(feature = "segmenter"))]
const ENABLED_COMMUNITY_LANGUAGES: &[&str] = &[];

/// Returns the sorted slice of target community ISO language codes enabled in the
/// active Cargo feature configuration.
#[must_use]
pub const fn enabled_community_languages() -> &'static [&'static str] {
    ENABLED_COMMUNITY_LANGUAGES
}

/// Returns `true` when `lang` (after standard spaCy language alias normalization) is
/// enabled in the active Cargo feature set.
#[must_use]
pub fn is_community_language_enabled(lang: &str) -> bool {
    let canonical = canonicalize_lang_code(lang);
    #[cfg(feature = "all-segmenter-languages")]
    {
        if morpheme_segmentation::lookup_catalog_entry(canonical)
            .is_some_and(|entry| entry.is_feature_enabled)
        {
            return true;
        }
    }
    ENABLED_COMMUNITY_LANGUAGES
        .binary_search(&canonical)
        .is_ok()
}

pub(crate) fn canonicalize_lang_code(lang: &str) -> &str {
    #[cfg(feature = "segmenter")]
    {
        morpheme_segmentation::resolve_segmenter_lang_alias(lang)
    }
    #[cfg(not(feature = "segmenter"))]
    {
        spacy_rules::lang::resolve_lang_alias(lang)
    }
}

pub(crate) fn requires_bundled_dicts(canonical_lang: &str) -> bool {
    matches!(
        canonical_lang,
        "ar" | "fa" | "hu" | "id" | "th" | "tl" | "tr" | "ur" | "vi"
    )
}

pub(crate) fn missing_segmenter_feature_error(
    context: &str,
    lang_hint: Option<&str>,
) -> SpacyError {
    match lang_hint {
        Some(raw) if !raw.trim().is_empty() => {
            let canon = canonicalize_lang_code(raw.trim());
            if COMMUNITY_TARGET_LANGUAGES.binary_search(&canon).is_ok() {
                let dicts_note = if requires_bundled_dicts(canon) {
                    " and 'bundled-dicts'"
                } else {
                    ""
                };
                SpacyError::Config(format!(
                    "{context}: Cargo feature 'segmenter' (and 'lang-{canon}'{dicts_note}) is not enabled on 'spacy-resf-community-pipeline'."
                ))
            } else {
                SpacyError::Config(format!(
                    "{context}: Cargo feature 'segmenter' is not enabled on 'spacy-resf-community-pipeline' (requested language '{raw}')."
                ))
            }
        }
        _ => SpacyError::Config(format!(
            "{context}: Cargo feature 'segmenter' (plus the target 'lang-<iso>' feature) is not enabled on 'spacy-resf-community-pipeline'."
        )),
    }
}

/// Registers all Cargo feature-enabled community language specifications into `registry`.
///
/// Archetype A languages (`bg`, `cs`, `sk`, `la`) register native rule-pack
/// `LanguageSpec` entries, while Archetype B–D languages register specifications
/// bound to [`SEGMENTER_TOKENIZER_FACTORY_NAME`].
///
/// # Errors
///
/// Returns [`SpacyError::Config`] when the `segmenter` feature is disabled, or
/// propagates any registration validation error from `registry`.
pub fn register_community_languages(
    #[cfg_attr(not(feature = "segmenter"), allow(unused_variables))]
    registry: &mut LanguageRegistry,
) -> Result<()> {
    #[cfg(feature = "segmenter")]
    {
        debug_assert_eq!(
            SEGMENTER_TOKENIZER_FACTORY_NAME,
            morpheme_segmentation::SEGMENTER_TOKENIZER_FACTORY
        );
        morpheme_segmentation::register_segmenter_languages(registry)
    }
    #[cfg(not(feature = "segmenter"))]
    {
        Err(missing_segmenter_feature_error(
            "Cannot register community languages",
            None,
        ))
    }
}

/// Registers [`SEGMENTER_TOKENIZER_FACTORY_NAME`]
/// (`"morpheme_segmentation.SegmenterTokenizer.v1"`) under the `"tokenizers"`
/// namespace in `hub`.
///
/// # Errors
///
/// Returns [`SpacyError::Config`] when the `segmenter` feature is disabled, or
/// [`SpacyError::Registry`] if the factory is already registered in `hub`.
pub fn register_community_registries(
    #[cfg_attr(not(feature = "segmenter"), allow(unused_variables))] hub: &mut RegistryHub,
) -> Result<()> {
    #[cfg(feature = "segmenter")]
    {
        morpheme_segmentation::register_segmenter_registries(hub)
    }
    #[cfg(not(feature = "segmenter"))]
    {
        Err(missing_segmenter_feature_error(
            "Cannot register community tokenizer factory",
            None,
        ))
    }
}

/// Builds a [`LanguageRegistry`] combining the built-in `spacy-resf` languages
/// (`en` and `xx`) with all Cargo feature-enabled community languages.
///
/// # Errors
///
/// Returns [`SpacyError::Config`] when the `segmenter` feature is disabled.
pub fn community_language_registry() -> Result<LanguageRegistry> {
    #[cfg(feature = "segmenter")]
    {
        let mut registry = spacy_rules::lang::builtin_language_registry()?;
        register_community_languages(&mut registry)?;
        Ok(registry)
    }
    #[cfg(not(feature = "segmenter"))]
    {
        Err(missing_segmenter_feature_error(
            "Cannot construct community LanguageRegistry",
            None,
        ))
    }
}

/// Builds a [`RegistryHub`] combining all built-in `spacy-resf-ml` architectures,
/// layers, and tokenizers with [`SEGMENTER_TOKENIZER_FACTORY_NAME`].
///
/// # Errors
///
/// Returns [`SpacyError::Config`] when the `segmenter` feature is disabled.
pub fn community_registry_hub() -> Result<RegistryHub> {
    #[cfg(feature = "segmenter")]
    {
        let mut hub = spacy_ml::models::builtin_registry_hub()?;
        register_community_registries(&mut hub)?;
        Ok(hub)
    }
    #[cfg(not(feature = "segmenter"))]
    {
        Err(missing_segmenter_feature_error(
            "Cannot construct community RegistryHub",
            None,
        ))
    }
}
