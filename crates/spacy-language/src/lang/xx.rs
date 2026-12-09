//! Multilingual base language definition (`xx`), matching `spacy/lang/xx/__init__.py`.

use std::collections::BTreeMap;

use spacy_infra::config::ConfigValue;

use crate::defaults::{LanguageDefaults, LanguageSpec};

// DD:DQ-61 — Provide built-in multilingual language xx inheriting language-neutral defaults.

/// Built-in multilingual language specification (`lang = "xx"`), equivalent to `spacy.lang.xx.MultiLanguage`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XxLanguage;

impl LanguageSpec for XxLanguage {
    fn lang_code(&self) -> &str {
        "xx"
    }

    fn defaults(&self) -> LanguageDefaults {
        let mut defaults = LanguageDefaults::base();
        defaults.lang = String::from("xx");

        let mut overrides = BTreeMap::new();
        overrides.insert(
            String::from("nlp.lang"),
            ConfigValue::String(String::from("xx")),
        );
        // INVARIANT: The [nlp] section exists in DEFAULT_CONFIG_STR and accepts string overrides for `lang`.
        defaults
            .config
            .apply_overrides(&overrides)
            .expect("built-in default_config.cfg must contain [nlp] section for lang override");

        defaults
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xx_language_sets_lang_and_nlp_config_lang() {
        let spec = XxLanguage;
        assert_eq!(spec.lang_code(), "xx");
        let defaults = spec.defaults();
        assert_eq!(defaults.lang, "xx");
        assert_eq!(
            defaults.config.get_value("nlp.lang").unwrap(),
            &ConfigValue::String(String::from("xx"))
        );

        let vocab = defaults.create_vocab().unwrap();
        assert_eq!(vocab.lang(), "xx");
    }
}
