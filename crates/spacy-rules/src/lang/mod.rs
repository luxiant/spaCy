//! Built-in language registry integration, static ISO language alias mapping (`LANG_ALIASES`),
//! and English language rules (`EnLanguage`) without global mutable singletons (`DQ-107`, `DQ-108`, `DQ-109`).

pub mod en;

use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageSpec;

pub use en::EnLanguage;
pub use spacy_language::lang::{LanguageRegistry, XxLanguage};

// DD:DQ-107 — Provide static LANG_ALIASES mapping and resolve_lang_alias with user-registry-first lookup and E048 fallback.
// DD:DQ-109 — Provide builtin language spec and registry helpers for xx, en, and LANG_ALIASES without global singletons.

/// Static `(alias, canonical_code)` table ported verbatim from `spacy/util.py`'s `LANG_ALIASES`
/// (73 canonical language codes, 94 alias mappings).
pub const LANG_ALIASES: &[(&str, &str)] = &[
    ("afr", "af"),
    ("amh", "am"),
    ("ara", "ar"),
    ("aze", "az"),
    ("bul", "bg"),
    ("ben", "bn"),
    ("bod", "bo"),
    ("tib", "bo"),
    ("cat", "ca"),
    ("ces", "cs"),
    ("cze", "cs"),
    ("dan", "da"),
    ("deu", "de"),
    ("ger", "de"),
    ("ell", "el"),
    ("gre", "el"),
    ("eng", "en"),
    ("spa", "es"),
    ("est", "et"),
    ("eus", "eu"),
    ("baq", "eu"),
    ("fas", "fa"),
    ("per", "fa"),
    ("fin", "fi"),
    ("fao", "fo"),
    ("fra", "fr"),
    ("fre", "fr"),
    ("gle", "ga"),
    ("gla", "gd"),
    ("guj", "gu"),
    ("heb", "he"),
    ("iw", "he"),
    ("hin", "hi"),
    ("hrv", "hr"),
    ("scr", "hr"),
    ("hun", "hu"),
    ("hye", "hy"),
    ("ind", "id"),
    ("in", "id"),
    ("isl", "is"),
    ("ice", "is"),
    ("ita", "it"),
    ("jpn", "ja"),
    ("kan", "kn"),
    ("kor", "ko"),
    ("kir", "ky"),
    ("lat", "la"),
    ("ltz", "lb"),
    ("lug", "lg"),
    ("lit", "lt"),
    ("lav", "lv"),
    ("mkd", "mk"),
    ("mac", "mk"),
    ("mal", "ml"),
    ("mar", "mr"),
    ("msa", "ms"),
    ("may", "ms"),
    ("nob", "nb"),
    ("nep", "ne"),
    ("nld", "nl"),
    ("dut", "nl"),
    ("nno", "nn"),
    ("pol", "pl"),
    ("por", "pt"),
    ("ron", "ro"),
    ("rom", "ro"),
    ("mo", "ro"),
    ("mol", "ro"),
    ("rus", "ru"),
    ("san", "sa"),
    ("sin", "si"),
    ("slk", "sk"),
    ("slo", "sk"),
    ("slv", "sl"),
    ("sqi", "sq"),
    ("alb", "sq"),
    ("srp", "sr"),
    ("scc", "sr"),
    ("swe", "sv"),
    ("tam", "ta"),
    ("tel", "te"),
    ("tha", "th"),
    ("tir", "ti"),
    ("tgl", "tl"),
    ("tsn", "tn"),
    ("tur", "tr"),
    ("tat", "tt"),
    ("ukr", "uk"),
    ("urd", "ur"),
    ("viw", "vi"),
    ("yor", "yo"),
    ("zho", "zh"),
    ("chi", "zh"),
    ("mul", "xx"),
];

/// Resolve an ISO language code alias to its canonical spaCy language code.
///
/// Returns `lang` unchanged if it does not appear as an alias in [`LANG_ALIASES`].
#[must_use]
pub fn resolve_lang_alias(lang: &str) -> &str {
    for &(alias, canonical) in LANG_ALIASES {
        if alias == lang {
            return canonical;
        }
    }
    lang
}

/// Look up a built-in [`LanguageSpec`] (`"xx"`, `"en"`, and their aliases in [`LANG_ALIASES`]).
///
/// Returns [`SpacyError::Domain`] (`E048`) when no built-in language matches `lang`.
pub fn builtin_language_spec(lang: &str) -> Result<Arc<dyn LanguageSpec>> {
    match resolve_lang_alias(lang) {
        "xx" => Ok(Arc::new(XxLanguage)),
        "en" => Ok(Arc::new(EnLanguage)),
        _ => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import language {lang} or any matching language from spacy.lang: built-in language '{lang}' is not available."
            ),
        )),
    }
}

/// Register the built-in `spacy-rules` languages (`"xx"` and `"en"`) into `registry`
/// without overwriting any language code already registered by the caller.
pub fn register_builtin_languages(registry: &mut LanguageRegistry) -> Result<()> {
    if !registry.contains("xx") {
        registry.register(Arc::new(XxLanguage))?;
    }
    if !registry.contains("en") {
        registry.register(Arc::new(EnLanguage))?;
    }
    Ok(())
}

/// Construct a [`LanguageRegistry`] pre-populated with built-in `"xx"` and `"en"` languages.
pub fn builtin_language_registry() -> Result<LanguageRegistry> {
    let mut registry = LanguageRegistry::new();
    register_builtin_languages(&mut registry)?;
    Ok(registry)
}

/// Look up a [`LanguageSpec`] in `registry`, checking the exact `lang` code first
/// before applying [`resolve_lang_alias`] so custom user-registered alias overrides take precedence.
///
/// Returns [`SpacyError::Domain`] (`E048`) if neither `lang` nor its resolved alias is registered.
pub fn get_lang_spec_from_registry(
    registry: &LanguageRegistry,
    lang: &str,
) -> Result<Arc<dyn LanguageSpec>> {
    if registry.contains(lang) {
        return registry.get(lang);
    }
    let resolved = resolve_lang_alias(lang);
    if resolved != lang && registry.contains(resolved) {
        return registry.get(resolved);
    }
    Err(SpacyError::domain(
        "E048",
        format!(
            "Can't import language {lang} or any matching language from spacy.lang: language '{lang}' is not registered."
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use spacy_language::defaults::LanguageDefaults;

    struct CustomAliasLang {
        code: String,
    }

    impl LanguageSpec for CustomAliasLang {
        fn lang_code(&self) -> &str {
            &self.code
        }

        fn defaults(&self) -> LanguageDefaults {
            let mut d = LanguageDefaults::base();
            d.lang = self.code.clone();
            d
        }
    }

    #[test]
    fn lang_aliases_table_counts_and_resolution_match_upstream() {
        assert_eq!(LANG_ALIASES.len(), 94);
        let canonicals: BTreeSet<&str> = LANG_ALIASES.iter().map(|&(_, c)| c).collect();
        assert_eq!(canonicals.len(), 73);
        let aliases: BTreeSet<&str> = LANG_ALIASES.iter().map(|&(a, _)| a).collect();
        assert_eq!(aliases.len(), 94);

        assert_eq!(resolve_lang_alias("mul"), "xx");
        assert_eq!(resolve_lang_alias("eng"), "en");
        assert_eq!(resolve_lang_alias("fre"), "fr");
        assert_eq!(resolve_lang_alias("mol"), "ro");
        assert_eq!(resolve_lang_alias("iw"), "he");
        assert_eq!(resolve_lang_alias("en"), "en");
        assert_eq!(resolve_lang_alias("zzz"), "zzz");
    }

    #[test]
    fn builtin_specs_and_registry_prefer_exact_user_registration_over_aliases() {
        assert_eq!(builtin_language_spec("xx").unwrap().lang_code(), "xx");
        assert_eq!(builtin_language_spec("mul").unwrap().lang_code(), "xx");
        assert_eq!(builtin_language_spec("en").unwrap().lang_code(), "en");
        assert_eq!(builtin_language_spec("eng").unwrap().lang_code(), "en");
        assert_eq!(
            builtin_language_spec("fr").err().unwrap().code(),
            Some("E048")
        );
        assert_eq!(
            builtin_language_spec("fra").err().unwrap().code(),
            Some("E048")
        );

        let mut reg = builtin_language_registry().unwrap();
        assert_eq!(reg.languages(), vec!["en", "xx"]);
        assert_eq!(
            get_lang_spec_from_registry(&reg, "mul")
                .unwrap()
                .lang_code(),
            "xx"
        );
        assert_eq!(
            get_lang_spec_from_registry(&reg, "eng")
                .unwrap()
                .lang_code(),
            "en"
        );

        // User explicitly registering "mul" overrides alias fallback to "xx".
        reg.register(Arc::new(CustomAliasLang {
            code: String::from("mul"),
        }))
        .unwrap();
        assert_eq!(
            get_lang_spec_from_registry(&reg, "mul")
                .unwrap()
                .lang_code(),
            "mul"
        );
        assert_eq!(
            get_lang_spec_from_registry(&reg, "unknown")
                .err()
                .unwrap()
                .code(),
            Some("E048")
        );
    }
}
