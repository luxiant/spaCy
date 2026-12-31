//! Community pipeline loading adapters delegating to `spacy_ml::load_with_options`
//! with explicit community language and tokenizer registries.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::Language;
use spacy_language::pipeline::FactoryRegistry;
use spacy_ml::LoadOptions;

use crate::registry::{
    COMMUNITY_TARGET_LANGUAGES, SEGMENTER_TOKENIZER_FACTORY_NAME, canonicalize_lang_code,
    community_language_registry, community_registry_hub, is_community_language_enabled,
    missing_segmenter_feature_error, requires_bundled_dicts,
};

// DD:DQ-376 — Keep config.cfg tokenizer settings authoritative without silent overrides and surface missing feature diagnostics.
// DD:DQ-377 — Inject community_language_registry, builtin_factory_registry, and community_registry_hub into omitted slots and delegate to spacy_ml::load_with_options.

/// Options configuring [`load_community_model_with_options`].
#[derive(Default)]
pub struct CommunityLoadOptions<'a> {
    /// Component names to disable after loading.
    pub disable: Vec<String>,
    /// Optional explicit allowlist of components to keep enabled.
    pub enable: Option<Vec<String>>,
    /// Component or serialization names excluded from creation and disk restoration.
    pub exclude: Vec<String>,
    /// Dot-path configuration overrides applied on top of `config.cfg`.
    pub config_overrides: BTreeMap<String, ConfigValue>,
    /// Optional caller-supplied [`LanguageRegistry`] (defaults to [`community_language_registry`]).
    pub language_registry: Option<&'a LanguageRegistry>,
    /// Optional caller-supplied [`FactoryRegistry`] (defaults to `spacy_ml::pipeline::builtin_factory_registry`).
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional caller-supplied [`RegistryHub`] (defaults to [`community_registry_hub`]).
    pub registry_hub: Option<&'a RegistryHub>,
    /// Explicit local directories searched before `SPACY_MODEL_PATH`, `SPACY_MODEL_DIR`, and `default_models_dir()`.
    pub search_paths: Vec<PathBuf>,
}

impl std::fmt::Debug for CommunityLoadOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommunityLoadOptions")
            .field("disable", &self.disable)
            .field("enable", &self.enable)
            .field("exclude", &self.exclude)
            .field("config_overrides", &self.config_overrides)
            .field("has_language_registry", &self.language_registry.is_some())
            .field("has_factory_registry", &self.factory_registry.is_some())
            .field("has_registry_hub", &self.registry_hub.is_some())
            .field("search_paths", &self.search_paths)
            .finish()
    }
}

impl<'a> CommunityLoadOptions<'a> {
    /// Creates default [`CommunityLoadOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets explicit model search directories consulted before environment variables.
    #[must_use]
    pub fn with_search_paths(mut self, search_paths: Vec<PathBuf>) -> Self {
        self.search_paths = search_paths;
        self
    }

    /// Sets component names to disable after pipeline assembly.
    #[must_use]
    pub fn with_disable(mut self, disable: Vec<String>) -> Self {
        self.disable = disable;
        self
    }

    /// Sets an explicit allowlist of enabled components.
    #[must_use]
    pub fn with_enable(mut self, enable: Vec<String>) -> Self {
        self.enable = Some(enable);
        self
    }

    /// Sets component names to exclude from loading.
    #[must_use]
    pub fn with_exclude(mut self, exclude: Vec<String>) -> Self {
        self.exclude = exclude;
        self
    }

    /// Overrides the [`LanguageRegistry`] instead of constructing [`community_language_registry`].
    #[must_use]
    pub const fn with_language_registry(mut self, registry: &'a LanguageRegistry) -> Self {
        self.language_registry = Some(registry);
        self
    }

    /// Overrides the [`FactoryRegistry`] instead of `spacy_ml::pipeline::builtin_factory_registry`.
    #[must_use]
    pub const fn with_factory_registry(mut self, registry: &'a FactoryRegistry) -> Self {
        self.factory_registry = Some(registry);
        self
    }

    /// Overrides the [`RegistryHub`] instead of constructing [`community_registry_hub`].
    #[must_use]
    pub const fn with_registry_hub(mut self, hub: &'a RegistryHub) -> Self {
        self.registry_hub = Some(hub);
        self
    }
}

/// Creates a blank [`Language`] pipeline for `lang` with all 21 built-in rule and
/// neural factories plus Cargo feature-enabled community languages and tokenizers.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] if the `segmenter` feature (or `bundled-dicts`
///   for a dictionary-backed language) is disabled.
/// - Returns [`SpacyError::Domain`] (`E048`) naming the missing `lang-<iso>` feature
///   if `lang` is not enabled or not registered.
pub fn blank_community(lang: &str) -> Result<Language> {
    let trimmed = lang.trim();
    if trimmed.is_empty() {
        return Err(SpacyError::domain(
            "E048",
            "Language code passed to blank_community must not be empty.",
        ));
    }
    load_community_model_with_options(format!("blank:{trimmed}"), CommunityLoadOptions::default())
}

/// Loads a community [`Language`] pipeline from `"blank:<lang>"`, a local directory,
/// or the standard five-stage `spacy-resf` model search path.
///
/// # Errors
///
/// Returns [`SpacyError::Config`] or [`SpacyError::Domain`] (`E048`/`E050`/`E053`)
/// if required Cargo features are disabled or the model directory is missing/invalid.
pub fn load_community_model(name_or_path: impl AsRef<Path>) -> Result<Language> {
    load_community_model_with_options(name_or_path, CommunityLoadOptions::default())
}

/// Loads a community [`Language`] pipeline with explicit [`CommunityLoadOptions`].
///
/// Never mutates the model's `config.cfg` silently. Any omitted registry slot on
/// `options` is populated with [`community_language_registry`],
/// [`spacy_ml::pipeline::builtin_factory_registry`], and [`community_registry_hub`]
/// before delegating to [`spacy_ml::load_with_options`].
///
/// # Errors
///
/// Returns [`SpacyError::Config`] when `segmenter` or `bundled-dicts` is missing,
/// [`SpacyError::Domain`] (`E048`) when a required `lang-<iso>` feature is disabled,
/// or propagates path/config/deserialization errors from [`spacy_ml::load_with_options`].
pub fn load_community_model_with_options(
    name_or_path: impl AsRef<Path>,
    options: CommunityLoadOptions<'_>,
) -> Result<Language> {
    let target = name_or_path.as_ref();
    let lang_hint = infer_target_lang_hint(target, &options.search_paths);

    let owned_lang_reg = match options.language_registry {
        Some(_) => None,
        None => Some(community_language_registry().map_err(|_| {
            missing_segmenter_feature_error(
                "Cannot load community language pipeline",
                lang_hint.as_deref(),
            )
        })?),
    };
    let effective_lang_reg = match (&options.language_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in load_community_model_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(spacy_ml::pipeline::builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in load_community_model_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(community_registry_hub().map_err(|_| {
            missing_segmenter_feature_error(
                "Cannot load community tokenizer registry",
                lang_hint.as_deref(),
            )
        })?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in load_community_model_with_options",
            )));
        }
    };

    spacy_ml::load_with_options(
        target,
        LoadOptions {
            vocab: None,
            disable: options.disable,
            enable: options.enable,
            exclude: options.exclude,
            config_overrides: options.config_overrides,
            language_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: Some(effective_hub),
            ops: None,
            search_paths: options.search_paths,
        },
    )
    .map_err(|err| enrich_community_load_error(err, lang_hint.as_deref()))
}

fn infer_target_lang_hint(target: &Path, search_paths: &[PathBuf]) -> Option<String> {
    if let Some(raw_str) = target.to_str()
        && let Some(blank_lang) = raw_str.strip_prefix("blank:")
    {
        return Some(String::from(blank_lang.trim()));
    }

    if let Some(cfg_path) = locate_existing_config_cfg(target, search_paths)
        && let Ok(cfg) = Config::from_file(&cfg_path)
        && let Ok(ConfigValue::String(lang)) = cfg.get_value("nlp.lang")
        && !lang.trim().is_empty()
    {
        return Some(lang.clone());
    }
    None
}

fn locate_existing_config_cfg(target: &Path, search_paths: &[PathBuf]) -> Option<PathBuf> {
    if target.join("config.cfg").is_file() {
        return Some(target.join("config.cfg"));
    }
    for base in search_paths {
        let cand = base.join(target);
        if cand.join("config.cfg").is_file() {
            return Some(cand.join("config.cfg"));
        }
        if cand.is_dir()
            && let Ok(entries) = fs::read_dir(&cand)
        {
            let mut sub_cfgs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("config.cfg"))
                .filter(|p| p.is_file())
                .collect();
            sub_cfgs.sort();
            if let Some(first) = sub_cfgs.into_iter().next() {
                return Some(first);
            }
        }
    }
    None
}

fn enrich_community_load_error(err: SpacyError, lang_hint: Option<&str>) -> SpacyError {
    if err.code() == Some("E048")
        && let Some(raw_lang) = lang_hint
    {
        let canon = canonicalize_lang_code(raw_lang);
        if !is_community_language_enabled(canon)
            && COMMUNITY_TARGET_LANGUAGES.binary_search(&canon).is_ok()
        {
            let dicts_note = if requires_bundled_dicts(canon) {
                " (and 'bundled-dicts')"
            } else {
                ""
            };
            return SpacyError::domain(
                "E048",
                format!(
                    "Cannot load community language '{canon}': Cargo feature 'lang-{canon}'{dicts_note} is not enabled on 'spacy-resf-community-pipeline'."
                ),
            );
        }
        #[cfg(feature = "segmenter")]
        if !is_community_language_enabled(canon)
            && let Some(cat) = morpheme_segmentation::lookup_catalog_entry(canon)
            && !cat.is_feature_enabled
        {
            return SpacyError::domain(
                "E048",
                format!(
                    "Cannot load language '{}': Cargo feature '{}' (via 'all-segmenter-languages') is not enabled.",
                    cat.lang_code, cat.feature_name
                ),
            );
        }
    }

    if let SpacyError::Registry(ref msg) = err
        && msg.contains(SEGMENTER_TOKENIZER_FACTORY_NAME)
    {
        return SpacyError::Config(format!(
            "Tokenizer '{SEGMENTER_TOKENIZER_FACTORY_NAME}' is not registered in the active RegistryHub; enable Cargo feature 'segmenter' (plus the target 'lang-<iso>' feature) or call register_community_registries(&mut hub): {msg}"
        ));
    }

    err
}
