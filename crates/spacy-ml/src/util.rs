//! Unified Layer 6 ML utility surface uniting `spacy_rules::util` helpers with
//! `spacy_ml` integrated config, disk, and top-level model loaders (`DQ-139`, `DQ-156`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_infra::config::Config;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};

use crate::LoadOptions;

// DD:DQ-139 — Route load_model_from_config and load_model_from_path through spacy_ml built-in languages, factories, ML registry hub, and listener wiring.
// DD:DQ-156 — Unify load_model and load_model_from_path onto the single spacy_ml::load_with_options / load_from_disk_with_options pipeline.
// DD:DQ-226 — Provide std::env-only default_models_dir() for stage-5 spacy::load lookup and spacy download installation.

pub use spacy_rules::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, LANG_ALIASES, ensure_path,
    filter_match_spans, filter_spans, from_bytes_map, from_disk_dir, load_config,
    load_config_from_str, resolve_lang_alias, to_bytes_map, to_disk_dir,
};

/// Resolve the per-user default directory where `spacy download` installs models and where
/// [`crate::load_with_options`] searches as stage 5 (`DQ-226`).
///
/// Uses only standard environment variables without external directory crates:
/// - Windows: `%LOCALAPPDATA%\spacy\models`
/// - macOS: `$HOME/Library/Application Support/spacy/models`
/// - Linux / other Unix: `$XDG_DATA_HOME/spacy/models` if non-empty, otherwise
///   `$HOME/.local/share/spacy/models`
#[must_use]
pub fn default_models_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        default_models_dir_windows(std::env::var_os("LOCALAPPDATA"))
    }
    #[cfg(target_os = "macos")]
    {
        default_models_dir_macos(std::env::var_os("HOME"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        default_models_dir_unix(std::env::var_os("XDG_DATA_HOME"), std::env::var_os("HOME"))
    }
}

#[cfg(any(target_os = "windows", test))]
fn default_models_dir_windows(local_app_data: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let base = local_app_data.filter(|v| !v.is_empty())?;
    Some(PathBuf::from(base).join("spacy").join("models"))
}

#[cfg(any(target_os = "macos", test))]
fn default_models_dir_macos(home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join("Library")
            .join("Application Support")
            .join("spacy")
            .join("models"),
    )
}

#[cfg(any(not(any(target_os = "windows", target_os = "macos")), test))]
fn default_models_dir_unix(
    xdg_data_home: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    if let Some(xdg) = xdg_data_home.filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("spacy").join("models"));
    }
    let base = home.filter(|v| !v.is_empty())?;
    Some(
        PathBuf::from(base)
            .join(".local")
            .join("share")
            .join("spacy")
            .join("models"),
    )
}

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

/// Load a [`Language`] pipeline via the unified [`crate::load_with_options`] resolution path (`DQ-156`).
pub fn load_model(name_or_path: impl AsRef<Path>, options: LoadOptions<'_>) -> Result<Language> {
    crate::load_with_options(name_or_path, options)
}

/// Assemble a [`Language`] pipeline from `config` using built-in `spacy-ml` languages,
/// all 21 factories, `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners`.
pub fn load_model_from_config(config: &Config, options: FromConfigOptions<'_>) -> Result<Language> {
    crate::from_config_with_options(config, options)
}

/// Load a [`Language`] pipeline from a local directory path using built-in `spacy-ml` languages,
/// all 21 factories, `builtin_registry_hub()`, and automatic `connect_tok2vec_listeners`.
pub fn load_model_from_path(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    crate::load_from_disk_with_options(path, options)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use super::*;
    use crate::{SpanCategorizer, TextCategorizer, blank, load_with_options};

    #[test]
    fn default_models_dir_platform_helpers_match_contract() {
        assert_eq!(
            default_models_dir_unix(
                Some(OsString::from("/xdg")),
                Some(OsString::from("/home/u"))
            ),
            Some(PathBuf::from("/xdg/spacy/models"))
        );
        assert_eq!(
            default_models_dir_unix(Some(OsString::from("")), Some(OsString::from("/home/u"))),
            Some(PathBuf::from("/home/u/.local/share/spacy/models"))
        );
        assert_eq!(default_models_dir_unix(None, None), None);
        assert_eq!(
            default_models_dir_macos(Some(OsString::from("/Users/u"))),
            Some(PathBuf::from(
                "/Users/u/Library/Application Support/spacy/models"
            ))
        );
        assert_eq!(
            default_models_dir_windows(Some(OsString::from("C:/Users/u/AppData/Local"))),
            Some(PathBuf::from("C:/Users/u/AppData/Local/spacy/models"))
        );
    }

    #[test]
    fn load_search_paths_take_priority_over_stage5_and_set_threshold_updates_cfg() {
        let tmp = std::env::temp_dir().join(format!("spacy_ml_c04_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let model_dir = tmp.join("demo_model_c04");
        std::fs::create_dir_all(&model_dir).unwrap();

        let mut nlp = blank("en").unwrap();
        nlp.add_pipe("textcat_multilabel", Default::default())
            .unwrap();
        nlp.add_pipe("spancat", Default::default()).unwrap();

        {
            let tc = nlp
                .get_pipe_mut("textcat_multilabel")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<TextCategorizer>()
                .unwrap();
            assert!((tc.threshold() - 0.5).abs() < 1e-6);
            tc.set_threshold(0.75).unwrap();
            assert!((tc.threshold() - 0.75).abs() < 1e-6);
            assert!(tc.set_threshold(f32::NAN).is_err());
        }
        {
            let sc = nlp
                .get_pipe_mut("spancat")
                .unwrap()
                .as_any_mut()
                .downcast_mut::<SpanCategorizer>()
                .unwrap();
            assert!((sc.threshold() - 0.5).abs() < 1e-6);
            sc.set_threshold(0.35).unwrap();
            assert!((sc.threshold() - 0.35).abs() < 1e-6);
            assert!(sc.set_threshold(f32::INFINITY).is_err());
        }

        nlp.to_disk(&model_dir, &[]).unwrap();

        let loaded = load_with_options(
            "demo_model_c04",
            LoadOptions {
                search_paths: vec![tmp.clone()],
                ..LoadOptions::default()
            },
        )
        .unwrap();
        let tc = loaded
            .get_pipe_as::<TextCategorizer>("textcat_multilabel")
            .unwrap();
        assert!((tc.threshold() - 0.75).abs() < 1e-6);
        let sc = loaded.get_pipe_as::<SpanCategorizer>("spancat").unwrap();
        assert!((sc.threshold() - 0.35).abs() < 1e-6);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
