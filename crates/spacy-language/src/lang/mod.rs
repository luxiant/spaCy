//! Language registry and built-in language lookup without global mutable singletons (`DQ-62`).

pub mod xx;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::defaults::LanguageSpec;

pub use xx::XxLanguage;

// DD:DQ-62 — Provide explicit &mut self LanguageRegistry and immutable builtin_language_spec under spacy_language::lang.

/// Deterministic, thread-safe registry of [`LanguageSpec`] implementations.
///
/// Uses external mutability (`&mut self`) and avoids process-global mutable singletons.
#[derive(Clone, Default)]
pub struct LanguageRegistry {
    specs: BTreeMap<String, Arc<dyn LanguageSpec>>,
}

impl fmt::Debug for LanguageRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let langs: Vec<&str> = self.specs.keys().map(String::as_str).collect();
        f.debug_struct("LanguageRegistry")
            .field("languages", &langs)
            .finish()
    }
}

impl LanguageRegistry {
    /// Create an empty [`LanguageRegistry`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            specs: BTreeMap::new(),
        }
    }

    /// Create a [`LanguageRegistry`] pre-populated with built-in languages (`"xx"`).
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.specs.insert(String::from("xx"), Arc::new(XxLanguage));
        reg
    }

    /// Register a new [`LanguageSpec`].
    ///
    /// Returns [`SpacyError::Registry`] if `lang_code()` is empty/whitespace or already registered.
    pub fn register(&mut self, spec: Arc<dyn LanguageSpec>) -> Result<()> {
        let code = validate_lang_code(spec.lang_code())?;
        if self.specs.contains_key(code) {
            return Err(SpacyError::Registry(format!(
                "language '{code}' is already registered"
            )));
        }
        self.specs.insert(code.to_string(), spec);
        Ok(())
    }

    /// Register or explicitly replace a [`LanguageSpec`], returning the previous entry if present.
    ///
    /// Returns [`SpacyError::Registry`] if `lang_code()` is empty or whitespace-only.
    pub fn register_or_replace(
        &mut self,
        spec: Arc<dyn LanguageSpec>,
    ) -> Result<Option<Arc<dyn LanguageSpec>>> {
        let code = validate_lang_code(spec.lang_code())?;
        Ok(self.specs.insert(code.to_string(), spec))
    }

    /// Look up a registered [`LanguageSpec`] by exact language code.
    ///
    /// Returns [`SpacyError::Domain`] (`E048`) if `lang` is not registered.
    pub fn get(&self, lang: &str) -> Result<Arc<dyn LanguageSpec>> {
        self.specs.get(lang).cloned().ok_or_else(|| {
            SpacyError::domain(
                "E048",
                format!(
                    "Can't import language {lang} or any matching language from spacy.lang: language '{lang}' is not registered."
                ),
            )
        })
    }

    /// Return `true` if `lang` is registered.
    #[must_use]
    pub fn contains(&self, lang: &str) -> bool {
        self.specs.contains_key(lang)
    }

    /// Remove and return the [`LanguageSpec`] registered for `lang`, if present.
    pub fn remove(&mut self, lang: &str) -> Option<Arc<dyn LanguageSpec>> {
        self.specs.remove(lang)
    }

    /// Return all registered language codes in deterministic ascending lexicographical order.
    #[must_use]
    pub fn languages(&self) -> Vec<&str> {
        self.specs.keys().map(String::as_str).collect()
    }

    /// Return the number of registered languages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Return `true` if no languages are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }
}

/// Immutable lookup for built-in languages (`"xx"`).
///
/// Accepts exact language codes only and returns [`SpacyError::Domain`] (`E048`) for unregistered codes.
pub fn builtin_language_spec(lang: &str) -> Result<Arc<dyn LanguageSpec>> {
    match lang {
        "xx" => Ok(Arc::new(XxLanguage)),
        _ => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import language {lang} or any matching language from spacy.lang: built-in language '{lang}' is not available."
            ),
        )),
    }
}

fn validate_lang_code(code: &str) -> Result<&str> {
    if code.is_empty() || code.trim() != code || code.chars().any(char::is_whitespace) {
        return Err(SpacyError::Registry(format!(
            "invalid language code '{code}': must be non-empty without whitespace"
        )));
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defaults::LanguageDefaults;

    struct CustomLang {
        code: String,
    }

    impl LanguageSpec for CustomLang {
        fn lang_code(&self) -> &str {
            &self.code
        }

        fn defaults(&self) -> LanguageDefaults {
            let mut d = LanguageDefaults::base();
            d.lang = self.code.clone();
            d
        }
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn language_registry_is_send_and_sync() {
        assert_send_sync::<LanguageRegistry>();
        assert_send_sync::<XxLanguage>();
    }

    #[test]
    fn language_registry_crud_ordering_and_errors() {
        let mut reg = LanguageRegistry::new();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);

        // Empty and whitespace codes rejected with Registry error.
        assert!(matches!(
            reg.register(Arc::new(CustomLang {
                code: String::new()
            })),
            Err(SpacyError::Registry(_))
        ));
        assert!(matches!(
            reg.register(Arc::new(CustomLang {
                code: String::from("a b")
            })),
            Err(SpacyError::Registry(_))
        ));

        let mut reg = LanguageRegistry::with_builtins();
        assert_eq!(reg.len(), 1);
        assert!(reg.contains("xx"));
        assert_eq!(reg.get("xx").unwrap().lang_code(), "xx");

        // Duplicate registration fails with Registry error.
        assert!(matches!(
            reg.register(Arc::new(XxLanguage)),
            Err(SpacyError::Registry(_))
        ));

        // Explicit replacement succeeds and returns prior spec.
        let prev = reg
            .register_or_replace(Arc::new(CustomLang {
                code: String::from("xx"),
            }))
            .unwrap();
        assert!(prev.is_some());

        reg.register(Arc::new(CustomLang {
            code: String::from("en"),
        }))
        .unwrap();
        reg.register(Arc::new(CustomLang {
            code: String::from("de"),
        }))
        .unwrap();
        assert_eq!(reg.languages(), vec!["de", "en", "xx"]);

        // Unregistered code and unmapped alias return E048.
        assert_eq!(reg.get("fr").err().unwrap().code(), Some("E048"));
        assert_eq!(reg.get("mul").err().unwrap().code(), Some("E048"));

        let removed = reg.remove("de");
        assert!(removed.is_some());
        assert!(!reg.contains("de"));
        assert_eq!(reg.languages(), vec!["en", "xx"]);
    }

    #[test]
    fn builtin_language_spec_resolves_xx_and_rejects_others_with_e048() {
        let xx = builtin_language_spec("xx").unwrap();
        assert_eq!(xx.lang_code(), "xx");
        assert_eq!(
            builtin_language_spec("en").err().unwrap().code(),
            Some("E048")
        );
        assert_eq!(
            builtin_language_spec("mul").err().unwrap().code(),
            Some("E048")
        );
    }
}
