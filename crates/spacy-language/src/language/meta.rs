//! Metadata model ([`LanguageMeta`], [`VectorsMetaInfo`]) matching spaCy's `meta.json` (`DQ-74`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-74 — Model LanguageMeta with standard spaCy meta.json fields and neutral ExtValue extras.
// DD:DQ-122 — Synchronize VectorsMetaInfo width, row count, key count, name, and mode from Vocab::with_vectors.

/// Default pipeline name used by spaCy when no custom model name is specified.
pub const DEFAULT_META_NAME: &str = "pipeline";

/// Default semantic version used by blank spaCy pipelines.
pub const DEFAULT_META_VERSION: &str = "0.0.0";

/// Default vector table mode string matching spaCy's `Vectors.mode`.
pub const DEFAULT_VECTORS_MODE: &str = "default";

/// Vector table summary embedded in `meta.json` under the `"vectors"` key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorsMetaInfo {
    /// Vector dimensionality (`0` when no vectors are loaded).
    pub width: usize,
    /// Number of stored vector rows (`0` when no vectors are loaded).
    pub vectors: usize,
    /// Number of keys mapped into the vector table (`0` when no vectors are loaded).
    pub keys: usize,
    /// Optional vector table identifier.
    pub name: Option<String>,
    /// Vector storage mode (for example `"default"`).
    pub mode: String,
}

impl Default for VectorsMetaInfo {
    fn default() -> Self {
        Self {
            width: 0,
            vectors: 0,
            keys: 0,
            name: None,
            mode: String::from(DEFAULT_VECTORS_MODE),
        }
    }
}

impl VectorsMetaInfo {
    /// Snapshot current vector metadata from `vocab`.
    pub fn from_vocab(vocab: &Vocab) -> Result<Self> {
        vocab.with_vectors(|vecs| Self {
            width: vecs.width(),
            vectors: vecs.shape().0,
            keys: vecs.n_keys(),
            name: vecs.name().map(str::to_string),
            mode: vecs.mode().as_str().to_string(),
        })
    }
}

/// Compute the default compatible spaCy version range string from crate version metadata.
#[must_use]
pub fn default_spacy_version_range() -> String {
    let version = env!("CARGO_PKG_VERSION");
    let mut parts = version.split('.');
    let major = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    format!(">={version},<{major}.{}.0", minor + 1)
}

fn default_meta_name() -> String {
    String::from(DEFAULT_META_NAME)
}

fn default_meta_version() -> String {
    String::from(DEFAULT_META_VERSION)
}

/// Structured pipeline metadata corresponding to spaCy's `meta.json`.
///
/// Standard metadata fields are stored directly, dynamic fields (`vectors`, `labels`,
/// `pipeline`, `components`, `disabled`) are kept synchronized by `Language`, and any
/// additional custom keys are preserved deterministically in `extra`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LanguageMeta {
    /// ISO language code (e.g. `"xx"`).
    pub lang: String,
    /// Pipeline or model name (defaults to `"pipeline"`).
    #[serde(default = "default_meta_name")]
    pub name: String,
    /// Pipeline version string (defaults to `"0.0.0"`).
    #[serde(default = "default_meta_version")]
    pub version: String,
    /// Compatible spaCy version range.
    #[serde(default = "default_spacy_version_range")]
    pub spacy_version: String,
    /// Human-readable description.
    pub description: String,
    /// Pipeline author name.
    pub author: String,
    /// Author email address.
    pub email: String,
    /// Project or model URL.
    pub url: String,
    /// License identifier.
    pub license: String,
    /// Build git version string, if recorded.
    pub spacy_git_version: String,
    /// Vector table summary synchronized from `Vocab::vectors`.
    pub vectors: VectorsMetaInfo,
    /// Component output labels keyed by component name.
    pub labels: BTreeMap<String, Vec<String>>,
    /// Active pipeline component names in execution order.
    pub pipeline: Vec<String>,
    /// All pipeline component names (active and disabled) in order.
    pub components: Vec<String>,
    /// Disabled component names in pipeline order.
    pub disabled: Vec<String>,
    /// Additional user-defined metadata keys flattened into `meta.json`.
    #[serde(flatten)]
    pub extra: BTreeMap<String, ExtValue>,
}

impl Default for LanguageMeta {
    fn default() -> Self {
        Self {
            lang: String::new(),
            name: default_meta_name(),
            version: default_meta_version(),
            spacy_version: default_spacy_version_range(),
            description: String::new(),
            author: String::new(),
            email: String::new(),
            url: String::new(),
            license: String::new(),
            spacy_git_version: String::new(),
            vectors: VectorsMetaInfo::default(),
            labels: BTreeMap::new(),
            pipeline: Vec::new(),
            components: Vec::new(),
            disabled: Vec::new(),
            extra: BTreeMap::new(),
        }
    }
}

impl LanguageMeta {
    /// Construct a default [`LanguageMeta`] initialized for `lang`.
    #[must_use]
    pub fn for_lang(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            ..Self::default()
        }
    }

    /// Overlay user-provided metadata onto defaults, preserving custom fields while
    /// falling back to `fallback_lang` when `user.lang` is empty.
    #[must_use]
    pub fn with_user_overrides(mut user: Self, fallback_lang: &str) -> Self {
        if user.lang.is_empty() {
            user.lang = fallback_lang.to_string();
        }
        if user.name.is_empty() {
            user.name = default_meta_name();
        }
        if user.version.is_empty() {
            user.version = default_meta_version();
        }
        if user.spacy_version.is_empty() {
            user.spacy_version = default_spacy_version_range();
        }
        user
    }

    /// Validate required `meta.json` settings (`lang`, `name`, `version`), returning
    /// [`SpacyError::Domain`] (`E054`) if any is empty.
    pub fn validate_required_settings(&self) -> Result<()> {
        for (setting, value) in [
            ("lang", self.lang.as_str()),
            ("name", self.name.as_str()),
            ("version", self.version.as_str()),
        ] {
            if value.is_empty() {
                return Err(SpacyError::domain(
                    "E054",
                    format!("No valid '{setting}' setting found in model meta.json."),
                ));
            }
        }
        Ok(())
    }
}
