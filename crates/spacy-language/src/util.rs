//! Layer 4 utility surface uniting low-level `spacy_core::util` helpers with
//! higher-level language, config, and local pipeline loaders (`DQ-81`, `DQ-82`, `DQ-83`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};

use crate::defaults::LanguageSpec;
use crate::lang::{LanguageRegistry, builtin_language_spec};
use crate::language::{FromConfigOptions, Language};

// DD:DQ-81 — Re-export spacy_core::util alongside Layer 4 loaders to prevent spacy-core <-> spacy-language cycles.
// DD:DQ-82 — Provide get_lang_class, get_lang_class_from_registry, load_config*, load_model_from_config, and load_model_from_path.
// DD:DQ-83 — Keep package-based spacy::load deferred to the ML arc while supporting local directory restoration.

pub use spacy_core::util::*;

/// Look up a built-in [`LanguageSpec`] by exact ISO language code (`E048` if unregistered).
pub fn get_lang_class(lang: &str) -> Result<Arc<dyn LanguageSpec>> {
    builtin_language_spec(lang)
}

/// Look up a [`LanguageSpec`] from an explicit [`LanguageRegistry`] (`E048` if unregistered).
pub fn get_lang_class_from_registry(
    registry: &LanguageRegistry,
    lang: &str,
) -> Result<Arc<dyn LanguageSpec>> {
    registry.get(lang)
}

/// Load a spaCy v3 `.cfg` file from `path`, applying optional dot-path `overrides`
/// and variable interpolation.
///
/// Returns [`SpacyError::Domain`] (`E053`) if `path` does not exist or is not a regular file.
pub fn load_config(
    path: impl AsRef<Path>,
    overrides: &BTreeMap<String, ConfigValue>,
    interpolate: bool,
) -> Result<Config> {
    let config_path = ensure_path(path);
    if !config_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!("Could not read config file from {}", config_path.display()),
        ));
    }
    let mut cfg = Config::from_file(&config_path)?;
    if !overrides.is_empty() {
        cfg.apply_overrides(overrides)?;
    }
    if interpolate {
        cfg = cfg.interpolate()?;
    }
    Ok(cfg)
}

/// Parse a spaCy v3 `.cfg` string, applying optional dot-path `overrides` and interpolation.
pub fn load_config_from_str(
    text: &str,
    overrides: &BTreeMap<String, ConfigValue>,
    interpolate: bool,
) -> Result<Config> {
    let mut cfg = Config::from_str(text)?;
    if !overrides.is_empty() {
        cfg.apply_overrides(overrides)?;
    }
    if interpolate {
        cfg = cfg.interpolate()?;
    }
    Ok(cfg)
}

/// Assemble a [`Language`] pipeline from a loaded [`Config`] and explicit [`FromConfigOptions`].
pub fn load_model_from_config(config: &Config, options: FromConfigOptions<'_>) -> Result<Language> {
    Language::from_config_with_options(config, options)
}

/// Load a [`Language`] pipeline from a local directory path (`E052`, `E053`, `E054`).
///
/// Shares a single implementation path with [`Language::load_from_disk`].
pub fn load_model_from_path(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    Language::load_from_disk(path, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(label: &str) -> std::path::PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_lang_util_{label}_{}_{seq}",
            std::process::id()
        ))
    }

    #[test]
    fn get_lang_class_and_load_config_errors_match_spacy_codes() {
        assert_eq!(get_lang_class("xx").unwrap().lang_code(), "xx");
        assert_eq!(get_lang_class("zz").err().unwrap().code(), Some("E048"));

        let reg = LanguageRegistry::with_builtins();
        assert_eq!(
            get_lang_class_from_registry(&reg, "xx")
                .unwrap()
                .lang_code(),
            "xx"
        );
        assert_eq!(
            get_lang_class_from_registry(&reg, "zz")
                .err()
                .unwrap()
                .code(),
            Some("E048")
        );

        let missing_cfg = temp_path("missing.cfg");
        assert_eq!(
            load_config(&missing_cfg, &BTreeMap::new(), false)
                .unwrap_err()
                .code(),
            Some("E053")
        );

        let missing_dir = temp_path("missing_model_dir");
        assert_eq!(
            load_model_from_path(&missing_dir, FromConfigOptions::default())
                .unwrap_err()
                .code(),
            Some("E052")
        );

        // Empty directory fails with E053 (missing meta.json) or missing config.cfg when meta provided.
        fs::create_dir_all(&missing_dir).unwrap();
        assert_eq!(
            load_model_from_path(&missing_dir, FromConfigOptions::default())
                .unwrap_err()
                .code(),
            Some("E053")
        );
        // Invalid meta.json missing required fields fails with E054.
        fs::write(
            missing_dir.join("meta.json"),
            r#"{"lang": "xx", "name": "", "version": "0.1.0"}"#,
        )
        .unwrap();
        assert_eq!(
            load_model_from_path(&missing_dir, FromConfigOptions::default())
                .unwrap_err()
                .code(),
            Some("E054")
        );
        let _ = fs::remove_dir_all(&missing_dir);
    }

    #[test]
    fn load_config_from_str_overrides_and_load_model_from_config() {
        let mut overrides = BTreeMap::new();
        overrides.insert(String::from("nlp.batch_size"), ConfigValue::Int(42));
        let cfg = load_config_from_str(
            "[variables]\nbs = 10\n[nlp]\nlang = \"xx\"\nbatch_size = ${variables.bs}\n",
            &overrides,
            true,
        )
        .unwrap();
        let nlp = load_model_from_config(&cfg, FromConfigOptions::default()).unwrap();
        assert_eq!(nlp.lang(), "xx");
        assert_eq!(nlp.batch_size(), 42);
    }
}
