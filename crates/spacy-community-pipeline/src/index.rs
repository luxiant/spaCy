//! Canonical schema, strict validator, embedded snapshot, and deterministic
//! query/filtering API for `community-models/registry.json`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::json_loads;

use crate::registry::canonicalize_lang_code;

// DD:DQ-349 — Align metadata payload cap at 10 MiB and archive byte cap at 2 GiB.
// DD:DQ-375 — Enforce schema_version == 1, sorted unique IDs, archetype/granularity consistency, -NC license safety, HTTPS mirrors, and 64-char lowercase SHA-256.
// DD:DQ-377 — Provide CommunityRegistry (from_str, from_file, validate, validate_for_testing, models, get, filter, bundled_snapshot) and RegistryFilter.

/// Canonical schema version expected in `community-models/registry.json`.
pub const EXPECTED_REGISTRY_SCHEMA_VERSION: u32 = 1;

/// Maximum permitted byte size of a `registry.json` document (10 MiB).
pub const MAX_REGISTRY_BYTES: usize = 10 * 1024 * 1024;

/// Maximum permitted compressed archive size in bytes for a single community model (2 GiB).
pub const MAX_ARCHIVE_SIZE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

const BUNDLED_REGISTRY_JSON: &str = include_str!("bundled_registry.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SemverOrderKey {
    major: u64,
    minor: u64,
    patch: u64,
    is_stable: bool,
}

/// Origin category of a community multilingual pipeline package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelOrigin {
    /// Re-packaged from an existing open-source community spaCy pipeline release.
    Mirrored,
    /// Trained clean-room from an attributed open corpus such as Universal Dependencies.
    Cleanroom,
}

impl ModelOrigin {
    /// Returns the canonical lowercase string identifier (`"mirrored"` or `"cleanroom"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mirrored => "mirrored",
            Self::Cleanroom => "cleanroom",
        }
    }

    /// Parses a [`ModelOrigin`] from `"mirrored"` or `"cleanroom"`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `raw` is not a recognized origin value.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "mirrored" => Ok(Self::Mirrored),
            "cleanroom" => Ok(Self::Cleanroom),
            other => Err(SpacyError::InvalidInput(format!(
                "Invalid model origin '{other}': expected 'mirrored' or 'cleanroom'."
            ))),
        }
    }
}

/// Runtime execution tier required to run a community pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeTier {
    /// CPU-native core `spacy-resf` neural and rule components.
    Core,
    /// Requires `spacy-resf-transformers` encoder components.
    Transformers,
    /// Requires an external bridge adapter crate.
    Adapter,
}

impl RuntimeTier {
    /// Returns the canonical lowercase string identifier (`"core"`, `"transformers"`, or `"adapter"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Transformers => "transformers",
            Self::Adapter => "adapter",
        }
    }

    /// Parses a [`RuntimeTier`] from `"core"`, `"transformers"`, or `"adapter"`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `raw` is unrecognized.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "core" => Ok(Self::Core),
            "transformers" => Ok(Self::Transformers),
            "adapter" => Ok(Self::Adapter),
            other => Err(SpacyError::InvalidInput(format!(
                "Invalid runtime tier '{other}': expected 'core', 'transformers', or 'adapter'."
            ))),
        }
    }
}

/// Tokenizer implementation family declared by a community pipeline entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    /// Native `spacy.Tokenizer.v1` driven by an Archetype A `LanguageSpec` rule pack.
    NativeRulePack,
    /// Polymorphic `"morpheme_segmentation.SegmenterTokenizer.v1"` `DocTokenizer` engine.
    MorphemeSegmenter,
}

impl TokenizerKind {
    /// Returns `"native_rule_pack"` or `"morpheme_segmenter"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeRulePack => "native_rule_pack",
            Self::MorphemeSegmenter => "morpheme_segmenter",
        }
    }
}

/// Morphological engine archetype classification (`A` through `D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TokenizerArchetype {
    /// Whitespace, affix regex, and exception rule-pack engine (`bg`, `cs`, `sk`, `la`).
    A,
    /// Agglutinative affix, clitic, and morphotactic FST engine (`hu`, `tr`, `fa`, `tl`, `id`, `ar`, `ur`).
    B,
    /// Unspaced or syllable-combining dictionary-graph engine (`th`, `vi`).
    C,
    /// Morphological candidate lattice and integer Viterbi engine (`ko`, `ja`).
    D,
}

impl TokenizerArchetype {
    /// Returns `"A"`, `"B"`, `"C"`, or `"D"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
        }
    }
}

/// Canonical segmentation output granularity configured in `[nlp.tokenizer]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationGranularity {
    /// Surface word tokens with stem and sub-morpheme metadata (`"word_with_morph"`).
    WordWithMorph,
    /// Syntactically independent clitics split from stems (`"clitic_split"`).
    CliticSplit,
    /// Fine-grained lexical and functional morpheme tokens (`"morpheme_split"`).
    MorphemeSplit,
}

impl SegmentationGranularity {
    /// Returns `"word_with_morph"`, `"clitic_split"`, or `"morpheme_split"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WordWithMorph => "word_with_morph",
            Self::CliticSplit => "clitic_split",
            Self::MorphemeSplit => "morpheme_split",
        }
    }

    /// Parses a [`SegmentationGranularity`] from its canonical `config.cfg` string value.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] on unknown strings without fallback.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "word_with_morph" => Ok(Self::WordWithMorph),
            "clitic_split" => Ok(Self::CliticSplit),
            "morpheme_split" => Ok(Self::MorphemeSplit),
            other => Err(SpacyError::InvalidInput(format!(
                "Unknown segmentation granularity '{other}': expected 'word_with_morph', 'clitic_split', or 'morpheme_split'."
            ))),
        }
    }
}

/// Tokenizer routing metadata and required Cargo feature flags for a community model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerBackend {
    /// Underlying tokenizer implementation kind.
    pub kind: TokenizerKind,
    /// Engine archetype (`A`–`D`).
    pub archetype: TokenizerArchetype,
    /// Fixed `config.cfg` granularity (`None` for Archetype `A`; `Some(_)` for Archetypes `B`–`D`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granularity: Option<SegmentationGranularity>,
    /// Cargo features on `spacy-resf-community-pipeline` required to load this model.
    pub required_features: Vec<String>,
}

/// Upstream attribution and training dataset provenance for a community model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelProvenance {
    /// Original author, lab, or community project attribution.
    pub author: String,
    /// Upstream repository, release, or paper HTTPS URL.
    pub source_url: String,
    /// Named training treebank or annotated corpus (for example `"UD_Hungarian-Szeged v2.14"`).
    pub dataset: String,
    /// Optional upstream commit, tag, or packaging revision note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

/// Immutable archive download location and cryptographic integrity metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MirrorSpec {
    /// HTTPS download URL of the `.tar.gz` archive asset.
    pub url: String,
    /// Expected 64-character lowercase hexadecimal SHA-256 digest of the archive file.
    pub sha256: String,
    /// Expected exact compressed archive byte length (`1..=2 GiB`).
    pub size_bytes: u64,
}

/// Metadata record describing a single community multilingual pipeline archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommunityModelEntry {
    /// Globally unique, lexicographically sorted identifier (`"<lang>_<name>-<version>"` or `"<lang>_<name>"`).
    pub id: String,
    /// Canonical ISO language code (for example `"hu"`, `"bg"`, `"th"`).
    pub lang: String,
    /// Pipeline short name (such as `"core_news_md"` or `"hu_core_news_md"`).
    pub name: String,
    /// SemVer package version (`"MAJOR.MINOR.PATCH"`).
    pub version: String,
    /// Compatible spaCy wire-format version specifier (for example `">=3.8.0,<3.9.0"` or `"3.8"`).
    pub spacy_compat: String,
    /// Whether the model is mirrored from an upstream release or trained clean-room.
    pub origin: ModelOrigin,
    /// Ordered list of active pipeline component names.
    pub pipeline: Vec<String>,
    /// Required runtime execution tier.
    pub runtime_tier: RuntimeTier,
    /// Tokenizer routing and feature gate requirements.
    pub tokenizer_backend: TokenizerBackend,
    /// SPDX license expression governing the model weights.
    pub license: String,
    /// Whether the model weights permit commercial use (`false` mandatory if `license` contains `-NC`).
    pub commercial_use: bool,
    /// Upstream author, URL, and training corpus provenance.
    pub provenance: ModelProvenance,
    /// Download mirror URL, SHA-256 digest, and exact byte count.
    pub mirror: MirrorSpec,
    /// Optional human-readable summary of the pipeline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional finite evaluation metrics keyed by metric name.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scores: BTreeMap<String, f64>,
}

impl CommunityModelEntry {
    /// Returns the canonical `<lang>_<name>` package prefix without duplicating `<lang>_`.
    #[must_use]
    pub fn package_name(&self) -> String {
        let lang_prefix = format!("{}_", self.lang);
        if self.name.starts_with(&lang_prefix) {
            self.name.clone()
        } else {
            format!("{}_{}", self.lang, self.name)
        }
    }
}

/// Declarative filter predicate for querying [`CommunityRegistry::filter`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegistryFilter {
    /// Optional ISO language code filter.
    pub lang: Option<String>,
    /// Optional origin (`Mirrored` vs `Cleanroom`) filter.
    pub origin: Option<ModelOrigin>,
    /// When `true`, retains only entries with `commercial_use == true`.
    pub commercial_only: bool,
    /// Optional runtime execution tier filter.
    pub runtime_tier: Option<RuntimeTier>,
    /// Optional required pipeline component name (for example `"ner"` or `"parser"`).
    pub component: Option<String>,
}

impl RegistryFilter {
    /// Creates an empty [`RegistryFilter`] matching all entries.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Filters entries by ISO language code.
    #[must_use]
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = Some(lang.into());
        self
    }

    /// Filters entries by [`ModelOrigin`].
    #[must_use]
    pub const fn with_origin(mut self, origin: ModelOrigin) -> Self {
        self.origin = Some(origin);
        self
    }

    /// Restricts results to commercially usable models when `commercial_only` is `true`.
    #[must_use]
    pub const fn with_commercial_only(mut self, commercial_only: bool) -> Self {
        self.commercial_only = commercial_only;
        self
    }

    /// Filters entries by [`RuntimeTier`].
    #[must_use]
    pub const fn with_runtime_tier(mut self, runtime_tier: RuntimeTier) -> Self {
        self.runtime_tier = Some(runtime_tier);
        self
    }

    /// Retains only models whose `pipeline` includes `component`.
    #[must_use]
    pub fn with_component(mut self, component: impl Into<String>) -> Self {
        self.component = Some(component.into());
        self
    }
}

/// Validated community multilingual model metadata index (`community-models/registry.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommunityRegistry {
    /// Schema format version (`1`).
    pub schema_version: u32,
    /// ISO 8601 UTC generation timestamp (`"YYYY-MM-DDTHH:MM:SSZ"`).
    pub generated_at: String,
    /// Lexicographically sorted, deduplicated model descriptors.
    pub models: Vec<CommunityModelEntry>,
}

impl FromStr for CommunityRegistry {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_str(s)
    }
}

impl CommunityRegistry {
    /// Parses and validates a JSON `registry.json` payload enforcing [`MAX_REGISTRY_BYTES`]
    /// and strict production HTTPS URL rules ([`Self::validate`]).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] or [`SpacyError::Serialization`] if the
    /// payload exceeds `10 MiB`, contains malformed JSON, or violates any schema invariant.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(raw: &str) -> Result<Self> {
        let registry = Self::parse_bounded_unvalidated(raw)?;
        registry.validate()?;
        Ok(registry)
    }

    /// Parses and validates a JSON `registry.json` payload permitting loopback HTTP URLs
    /// (`http://127.0.0.1` and `http://localhost`) for offline mock-server tests.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError`] if any schema rule other than loopback HTTP is violated.
    pub fn from_str_for_testing(raw: &str) -> Result<Self> {
        let registry = Self::parse_bounded_unvalidated(raw)?;
        registry.validate_for_testing()?;
        Ok(registry)
    }

    /// Reads, parses, and validates a `registry.json` file from `path` under [`MAX_REGISTRY_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`], [`SpacyError::InvalidInput`], or [`SpacyError::Serialization`]
    /// if the file cannot be read, exceeds `10 MiB`, or fails [`Self::validate`].
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let meta = fs::metadata(path_ref).map_err(SpacyError::Io)?;
        if meta.len() > (MAX_REGISTRY_BYTES as u64) {
            return Err(SpacyError::InvalidInput(format!(
                "Community registry file '{}' ({} bytes) exceeds maximum size limit of {MAX_REGISTRY_BYTES} bytes.",
                path_ref.display(),
                meta.len()
            )));
        }
        let raw = fs::read_to_string(path_ref).map_err(SpacyError::Io)?;
        Self::from_str(&raw)
    }

    /// Parses and validates the compile-time embedded `registry.json` snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError`] if the embedded snapshot violates [`Self::validate`].
    pub fn bundled_snapshot() -> Result<Self> {
        Self::from_str(BUNDLED_REGISTRY_JSON)
    }

    fn parse_bounded_unvalidated(raw: &str) -> Result<Self> {
        if raw.len() > MAX_REGISTRY_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "Community registry JSON payload ({} bytes) exceeds maximum size limit of {MAX_REGISTRY_BYTES} bytes.",
                raw.len()
            )));
        }
        json_loads(raw)
    }

    /// Validates all production schema invariants, requiring `https://` for mirror and source URLs.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] describing the first violated schema rule.
    pub fn validate(&self) -> Result<()> {
        self.validate_internal(false)
    }

    /// Validates all schema invariants while permitting local loopback HTTP URLs
    /// (`http://127.0.0.1` and `http://localhost`) for offline mock HTTP tests.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any schema rule (including non-loopback `http://`) fails.
    pub fn validate_for_testing(&self) -> Result<()> {
        self.validate_internal(true)
    }

    fn validate_internal(&self, allow_loopback_http: bool) -> Result<()> {
        if self.schema_version != EXPECTED_REGISTRY_SCHEMA_VERSION {
            return Err(SpacyError::InvalidInput(format!(
                "Unsupported community registry schema_version {} (expected {EXPECTED_REGISTRY_SCHEMA_VERSION}).",
                self.schema_version
            )));
        }
        if !is_valid_iso8601_utc(&self.generated_at) {
            return Err(SpacyError::InvalidInput(format!(
                "Invalid generated_at timestamp '{}': expected non-empty ISO 8601 UTC ('YYYY-MM-DDTHH:MM:SSZ').",
                self.generated_at
            )));
        }

        let mut prev_id: Option<&str> = None;
        for entry in &self.models {
            if let Some(prev) = prev_id {
                if entry.id == prev {
                    return Err(SpacyError::InvalidInput(format!(
                        "Duplicate community model id '{}' in registry.",
                        entry.id
                    )));
                }
                if entry.id.as_str() < prev {
                    return Err(SpacyError::InvalidInput(format!(
                        "Community registry models must be sorted lexicographically by id: '{}' appeared after '{prev}'.",
                        entry.id
                    )));
                }
            }
            validate_entry(entry, allow_loopback_http)?;
            prev_id = Some(entry.id.as_str());
        }
        Ok(())
    }

    /// Returns the full slice of validated model entries in ascending `id` order.
    #[must_use]
    pub fn models(&self) -> &[CommunityModelEntry] {
        &self.models
    }

    /// Looks up a model entry by its exact `id`.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&CommunityModelEntry> {
        self.models.iter().find(|entry| entry.id == id)
    }

    /// Resolves `query` by exact `id` first, or by `<lang>_<name>` package prefix
    /// selecting the highest SemVer entry compatible with spaCy 3.8 wire format.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `query` is empty, unsafe, or matches no entry.
    pub fn resolve_model(&self, query: &str) -> Result<&CommunityModelEntry> {
        let trimmed = query.trim();
        validate_safe_identifier("model query", trimmed)?;

        if let Some(exact) = self.get(trimmed) {
            return Ok(exact);
        }

        let mut best: Option<(SemverOrderKey, &CommunityModelEntry)> = None;
        let mut saw_incompatible = false;
        for entry in &self.models {
            if entry.package_name() == trimmed {
                if !is_spacy_3_8_compatible(&entry.spacy_compat) {
                    saw_incompatible = true;
                    continue;
                }
                let ver_key = parse_semver_key(&entry.version)?;
                match &best {
                    None => best = Some((ver_key, entry)),
                    Some((cur_key, cur_entry)) => {
                        if (ver_key, entry.id.as_str()) > (*cur_key, cur_entry.id.as_str()) {
                            best = Some((ver_key, entry));
                        }
                    }
                }
            }
        }

        if let Some((_, chosen)) = best {
            return Ok(chosen);
        }
        if saw_incompatible {
            return Err(SpacyError::InvalidInput(format!(
                "Community model '{trimmed}' exists in registry, but no version is compatible with spaCy 3.8 wire format."
            )));
        }
        Err(SpacyError::InvalidInput(format!(
            "Community model '{trimmed}' was not found in the community registry."
        )))
    }

    /// Returns all entries matching every active constraint in `filter`, preserving sorted `id` order.
    #[must_use]
    pub fn filter(&self, filter: &RegistryFilter) -> Vec<&CommunityModelEntry> {
        let normalized_lang = filter
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|raw| (raw, canonicalize_lang_code(raw)));
        let wanted_comp = filter
            .component
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        self.models
            .iter()
            .filter(|entry| {
                if let Some((raw_lang, canon_lang)) = normalized_lang
                    && entry.lang != raw_lang
                    && entry.lang != canon_lang
                {
                    return false;
                }
                if let Some(orig) = filter.origin
                    && entry.origin != orig
                {
                    return false;
                }
                if filter.commercial_only && !entry.commercial_use {
                    return false;
                }
                if let Some(tier) = filter.runtime_tier
                    && entry.runtime_tier != tier
                {
                    return false;
                }
                if let Some(comp) = wanted_comp
                    && !entry.pipeline.iter().any(|c| c == comp)
                {
                    return false;
                }
                true
            })
            .collect()
    }
}

fn validate_entry(entry: &CommunityModelEntry, allow_loopback_http: bool) -> Result<()> {
    validate_safe_identifier("id", &entry.id)?;
    validate_safe_identifier("lang", &entry.lang)?;
    validate_safe_identifier("name", &entry.name)?;
    validate_safe_identifier("version", &entry.version)?;

    if !(2..=3).contains(&entry.lang.len()) || !entry.lang.bytes().all(|b| b.is_ascii_lowercase()) {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': invalid ISO language code '{}' (expected 2–3 lowercase ASCII letters).",
            entry.id, entry.lang
        )));
    }

    let _semver = parse_semver_key(&entry.version).map_err(|err| {
        SpacyError::InvalidInput(format!(
            "Model '{}': invalid SemVer version '{}': {err}",
            entry.id, entry.version
        ))
    })?;

    let expected_pkg = entry.package_name();
    let expected_versioned = format!("{expected_pkg}-{}", entry.version);
    if entry.id != expected_pkg && entry.id != expected_versioned {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': id must match '{expected_pkg}' or '{expected_versioned}'.",
            entry.id
        )));
    }

    let compat = entry.spacy_compat.trim();
    if compat.is_empty()
        || has_unsafe_path_chars(compat)
        || !compat.bytes().any(|b| b.is_ascii_digit())
    {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': invalid spacy_compat '{}'.",
            entry.id, entry.spacy_compat
        )));
    }

    for comp in &entry.pipeline {
        validate_safe_identifier("pipeline component", comp)?;
    }

    validate_tokenizer_backend(&entry.id, &entry.tokenizer_backend)?;

    let license_trimmed = entry.license.trim();
    if license_trimmed.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': license must not be empty.",
            entry.id
        )));
    }
    if contains_non_commercial_spdx(license_trimmed) && entry.commercial_use {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': non-commercial SPDX license '{}' contradicts commercial_use == true.",
            entry.id, entry.license
        )));
    }

    if entry.provenance.author.trim().is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': provenance.author must not be empty.",
            entry.id
        )));
    }
    if entry.provenance.dataset.trim().is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': provenance.dataset must not be empty.",
            entry.id
        )));
    }
    if let Some(ref rev) = entry.provenance.revision
        && rev.trim().is_empty()
    {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': provenance.revision must not be blank when present.",
            entry.id
        )));
    }
    validate_https_or_loopback_url(
        &entry.id,
        "provenance.source_url",
        &entry.provenance.source_url,
        allow_loopback_http,
    )?;

    validate_https_or_loopback_url(
        &entry.id,
        "mirror.url",
        &entry.mirror.url,
        allow_loopback_http,
    )?;
    if !is_valid_sha256_lower_hex(&entry.mirror.sha256) {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': mirror.sha256 '{}' must be a 64-character lowercase hexadecimal digest.",
            entry.id, entry.mirror.sha256
        )));
    }
    if entry.mirror.size_bytes == 0 || entry.mirror.size_bytes > MAX_ARCHIVE_SIZE_BYTES {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': mirror.size_bytes ({}) must be in 1..={MAX_ARCHIVE_SIZE_BYTES}.",
            entry.id, entry.mirror.size_bytes
        )));
    }

    if let Some(ref desc) = entry.description
        && desc.trim().is_empty()
    {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{}': description must not be blank when present.",
            entry.id
        )));
    }
    for (metric, score) in &entry.scores {
        if metric.trim().is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "Model '{}': score metric key must not be empty.",
                entry.id
            )));
        }
        if !score.is_finite() {
            return Err(SpacyError::InvalidInput(format!(
                "Model '{}': score for '{metric}' must be finite, found {score}.",
                entry.id
            )));
        }
    }

    Ok(())
}

fn validate_tokenizer_backend(model_id: &str, backend: &TokenizerBackend) -> Result<()> {
    match backend.archetype {
        TokenizerArchetype::A => {
            if backend.kind != TokenizerKind::NativeRulePack {
                return Err(SpacyError::InvalidInput(format!(
                    "Model '{model_id}': Archetype A must use tokenizer kind 'native_rule_pack', found '{}'.",
                    backend.kind.as_str()
                )));
            }
            if backend.granularity.is_some() {
                return Err(SpacyError::InvalidInput(format!(
                    "Model '{model_id}': Archetype A ('native_rule_pack') must omit granularity (found {:?}).",
                    backend.granularity
                )));
            }
        }
        TokenizerArchetype::B | TokenizerArchetype::C | TokenizerArchetype::D => {
            if backend.kind != TokenizerKind::MorphemeSegmenter {
                return Err(SpacyError::InvalidInput(format!(
                    "Model '{model_id}': Archetype {} must use tokenizer kind 'morpheme_segmenter', found '{}'.",
                    backend.archetype.as_str(),
                    backend.kind.as_str()
                )));
            }
            if backend.granularity.is_none() {
                return Err(SpacyError::InvalidInput(format!(
                    "Model '{model_id}': Archetype {} ('morpheme_segmenter') requires an explicit granularity.",
                    backend.archetype.as_str()
                )));
            }
        }
    }

    for feat in &backend.required_features {
        validate_safe_identifier("required_features item", feat)?;
    }
    Ok(())
}

fn contains_non_commercial_spdx(license: &str) -> bool {
    let upper = license.to_ascii_uppercase();
    upper.contains("-NC-")
        || upper.ends_with("-NC")
        || upper.contains("-NC ")
        || upper.contains("BY-NC")
}

fn validate_https_or_loopback_url(
    model_id: &str,
    field_name: &str,
    url: &str,
    allow_loopback_http: bool,
) -> Result<()> {
    let trimmed = url.trim();
    if trimmed != url || trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(SpacyError::InvalidInput(format!(
            "Model '{model_id}': {field_name} '{url}' must be a non-empty URL without whitespace."
        )));
    }
    if let Some(rest) = trimmed.strip_prefix("https://") {
        if rest.is_empty() || rest.starts_with('/') {
            return Err(SpacyError::InvalidInput(format!(
                "Model '{model_id}': {field_name} '{url}' is missing a host name."
            )));
        }
        return Ok(());
    }
    if allow_loopback_http && is_loopback_http_url(trimmed) {
        return Ok(());
    }
    Err(SpacyError::InvalidInput(format!(
        "Model '{model_id}': {field_name} '{url}' must use 'https://'."
    )))
}

/// Returns `true` when `url` targets an HTTP loopback socket (`http://127.0.0.1` or `http://localhost`).
#[must_use]
pub fn is_loopback_http_url(url: &str) -> bool {
    for prefix in ["http://127.0.0.1", "http://localhost"] {
        if let Some(rest) = url.strip_prefix(prefix)
            && (rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
        {
            return true;
        }
    }
    false
}

fn is_valid_sha256_lower_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn has_unsafe_path_chars(s: &str) -> bool {
    s.contains('/') || s.contains('\\') || s.contains("..") || s.contains('\0')
}

fn validate_safe_identifier(field: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.trim() != value
        || value.chars().any(char::is_whitespace)
        || has_unsafe_path_chars(value)
    {
        return Err(SpacyError::InvalidInput(format!(
            "Invalid {field} '{value}': must be non-empty and must not contain whitespace or path traversal characters ('/', '\\', '..')."
        )));
    }
    Ok(())
}

fn parse_semver_key(raw: &str) -> Result<SemverOrderKey> {
    let without_build = match raw.split_once('+') {
        Some((core_and_pre, build)) => {
            if build.is_empty()
                || !build
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
            {
                return Err(SpacyError::InvalidInput(format!(
                    "malformed SemVer build metadata in '{raw}'"
                )));
            }
            core_and_pre
        }
        None => raw,
    };

    let (core, is_stable) = match without_build.split_once('-') {
        Some((c, pre)) => {
            if pre.is_empty()
                || !pre
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
            {
                return Err(SpacyError::InvalidInput(format!(
                    "malformed SemVer pre-release tag in '{raw}'"
                )));
            }
            (c, false)
        }
        None => (without_build, true),
    };

    let mut parts = core.split('.');
    let Some(maj_s) = parts.next() else {
        return Err(SpacyError::InvalidInput(String::from(
            "missing major version",
        )));
    };
    let Some(min_s) = parts.next() else {
        return Err(SpacyError::InvalidInput(String::from(
            "missing minor version",
        )));
    };
    let Some(pat_s) = parts.next() else {
        return Err(SpacyError::InvalidInput(String::from(
            "missing patch version",
        )));
    };
    if parts.next().is_some() {
        return Err(SpacyError::InvalidInput(String::from(
            "expected exactly three numeric SemVer components (MAJOR.MINOR.PATCH)",
        )));
    }

    let major = parse_semver_number(maj_s)?;
    let minor = parse_semver_number(min_s)?;
    let patch = parse_semver_number(pat_s)?;
    Ok(SemverOrderKey {
        major,
        minor,
        patch,
        is_stable,
    })
}

fn parse_semver_number(part: &str) -> Result<u64> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SpacyError::InvalidInput(format!(
            "non-numeric SemVer component '{part}'"
        )));
    }
    if part.len() > 1 && part.starts_with('0') {
        return Err(SpacyError::InvalidInput(format!(
            "leading zero in SemVer component '{part}'"
        )));
    }
    part.parse::<u64>()
        .map_err(|_| SpacyError::InvalidInput(format!("SemVer component '{part}' overflows u64")))
}

fn is_spacy_3_8_compatible(spec: &str) -> bool {
    let trimmed = spec.trim();
    if trimmed == "3.8" || trimmed.starts_with("3.8.") || trimmed == "^3.8" || trimmed == "~3.8" {
        return true;
    }
    let target = (3u64, 8u64, 0u64);
    let mut any_clause = false;
    for raw_clause in trimmed.split(',') {
        let clause = raw_clause.trim();
        if clause.is_empty() {
            return false;
        }
        any_clause = true;
        if let Some(ver_s) = clause.strip_prefix(">=") {
            let Some(v) = parse_loose_triple(ver_s.trim()) else {
                return false;
            };
            if target < v {
                return false;
            }
        } else if let Some(ver_s) = clause.strip_prefix("<=") {
            let Some(v) = parse_loose_triple(ver_s.trim()) else {
                return false;
            };
            if target > v {
                return false;
            }
        } else if let Some(ver_s) = clause.strip_prefix('>') {
            let Some(v) = parse_loose_triple(ver_s.trim()) else {
                return false;
            };
            if target <= v {
                return false;
            }
        } else if let Some(ver_s) = clause.strip_prefix('<') {
            let Some(v) = parse_loose_triple(ver_s.trim()) else {
                return false;
            };
            if target >= v {
                return false;
            }
        } else if let Some(ver_s) = clause.strip_prefix("==") {
            let v_trim = ver_s.trim();
            if !(v_trim == "3.8" || v_trim == "3.8.*" || v_trim.starts_with("3.8.")) {
                return false;
            }
        } else {
            return false;
        }
    }
    any_clause
}

fn parse_loose_triple(raw: &str) -> Option<(u64, u64, u64)> {
    let mut iter = raw.split('.');
    let maj: u64 = iter.next()?.parse().ok()?;
    let min: u64 = iter.next().unwrap_or("0").parse().ok()?;
    let pat: u64 = iter.next().unwrap_or("0").parse().ok()?;
    if iter.next().is_some() {
        return None;
    }
    Some((maj, min, pat))
}

fn is_valid_iso8601_utc(ts: &str) -> bool {
    let Some(without_z) = ts.strip_suffix('Z') else {
        return false;
    };
    if without_z.len() < 19 {
        return false;
    }
    let bytes = without_z.as_bytes();
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return false;
    }
    let Ok(year) = without_z[0..4].parse::<u32>() else {
        return false;
    };
    let Ok(month) = without_z[5..7].parse::<u32>() else {
        return false;
    };
    let Ok(day) = without_z[8..10].parse::<u32>() else {
        return false;
    };
    let Ok(hour) = without_z[11..13].parse::<u32>() else {
        return false;
    };
    let Ok(minute) = without_z[14..16].parse::<u32>() else {
        return false;
    };
    let Ok(second) = without_z[17..19].parse::<u32>() else {
        return false;
    };
    if year < 1970 || !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return false;
    }
    let is_leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap => 29,
        2 => 28,
        _ => return false,
    };
    if day == 0 || day > max_day {
        return false;
    }
    if without_z.len() > 19 {
        let frac = &without_z[19..];
        let Some(digits) = frac.strip_prefix('.') else {
            return false;
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(id: &str, lang: &str, name: &str, version: &str) -> CommunityModelEntry {
        CommunityModelEntry {
            id: String::from(id),
            lang: String::from(lang),
            name: String::from(name),
            version: String::from(version),
            spacy_compat: String::from(">=3.8.0,<3.9.0"),
            origin: ModelOrigin::Mirrored,
            pipeline: vec![
                String::from("tok2vec"),
                String::from("tagger"),
                String::from("ner"),
            ],
            runtime_tier: RuntimeTier::Core,
            tokenizer_backend: TokenizerBackend {
                kind: TokenizerKind::MorphemeSegmenter,
                archetype: TokenizerArchetype::B,
                granularity: Some(SegmentationGranularity::CliticSplit),
                required_features: vec![String::from("lang-hu"), String::from("bundled-dicts")],
            },
            license: String::from("CC-BY-SA-4.0"),
            commercial_use: true,
            provenance: ModelProvenance {
                author: String::from("HuSpaCy Authors"),
                source_url: String::from("https://github.com/huspacy/huspacy"),
                dataset: String::from("UD_Hungarian-Szeged + NerKor"),
                revision: Some(String::from("v3.8.0")),
            },
            mirror: MirrorSpec {
                url: String::from(
                    "https://github.com/luxiant/spacy/releases/download/community-models-v1/hu_core_news_md-1.0.0.tar.gz",
                ),
                sha256: String::from(
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                ),
                size_bytes: 1_048_576,
            },
            description: Some(String::from("Hungarian CPU pipeline.")),
            scores: BTreeMap::from([(String::from("ents_f"), 0.87)]),
        }
    }

    #[test]
    fn bundled_snapshot_parses_and_validates() {
        let reg = CommunityRegistry::bundled_snapshot().unwrap();
        assert_eq!(reg.schema_version, 1);
        assert_eq!(reg.generated_at, "2026-12-31T00:00:00Z");
        assert_eq!(reg.models().len(), 14);
    }

    #[test]
    fn rejects_schema_contradictions_tampering_and_loopback_in_production() {
        let base = CommunityRegistry {
            schema_version: 1,
            generated_at: String::from("2026-12-31T00:00:00Z"),
            models: vec![sample_entry(
                "hu_core_news_md-1.0.0",
                "hu",
                "core_news_md",
                "1.0.0",
            )],
        };
        assert!(base.validate().is_ok());

        // 1. Wrong schema_version
        let mut bad_ver = base.clone();
        bad_ver.schema_version = 2;
        assert!(bad_ver.validate().is_err());

        // 2. Non-UTC generated_at
        let mut bad_ts = base.clone();
        bad_ts.generated_at = String::from("2026-12-31 00:00:00");
        assert!(bad_ts.validate().is_err());

        // 3. Unsorted or duplicate model IDs
        let mut unsorted = base.clone();
        unsorted.models.insert(
            0,
            sample_entry("tr_core_news_md-1.0.0", "tr", "core_news_md", "1.0.0"),
        );
        assert!(unsorted.validate().is_err());

        let mut dup = base.clone();
        dup.models.push(sample_entry(
            "hu_core_news_md-1.0.0",
            "hu",
            "core_news_md",
            "1.0.0",
        ));
        assert!(dup.validate().is_err());

        // 4. Path traversal in id or name
        let mut traversal = base.clone();
        traversal.models[0].name = String::from("../evil");
        assert!(traversal.validate().is_err());

        // 5. Archetype A with granularity Some(_) or MorphemeSegmenter
        let mut bad_arch_a = base.clone();
        bad_arch_a.models[0].tokenizer_backend.archetype = TokenizerArchetype::A;
        bad_arch_a.models[0].tokenizer_backend.kind = TokenizerKind::NativeRulePack;
        bad_arch_a.models[0].tokenizer_backend.granularity =
            Some(SegmentationGranularity::WordWithMorph);
        assert!(bad_arch_a.validate().is_err());

        // 6. Archetype B without granularity
        let mut bad_arch_b = base.clone();
        bad_arch_b.models[0].tokenizer_backend.granularity = None;
        assert!(bad_arch_b.validate().is_err());

        // 7. SPDX -NC license with commercial_use == true
        let mut nc_contradiction = base.clone();
        nc_contradiction.models[0].license = String::from("CC-BY-NC-SA-4.0");
        nc_contradiction.models[0].commercial_use = true;
        assert!(nc_contradiction.validate().is_err());
        nc_contradiction.models[0].commercial_use = false;
        assert!(nc_contradiction.validate().is_ok());

        // 8. HTTP mirror URL rejected in validate(), loopback permitted only in validate_for_testing()
        let mut loopback = base.clone();
        loopback.models[0].mirror.url =
            String::from("http://127.0.0.1:8080/hu_core_news_md-1.0.0.tar.gz");
        assert!(loopback.validate().is_err());
        assert!(loopback.validate_for_testing().is_ok());

        let mut remote_http = base.clone();
        remote_http.models[0].mirror.url =
            String::from("http://example.com/hu_core_news_md-1.0.0.tar.gz");
        assert!(remote_http.validate().is_err());
        assert!(remote_http.validate_for_testing().is_err());

        // 9. Uppercase or short SHA-256 and out-of-range size_bytes
        let mut bad_sha = base.clone();
        bad_sha.models[0].mirror.sha256 =
            String::from("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD");
        assert!(bad_sha.validate().is_err());

        let mut zero_size = base.clone();
        zero_size.models[0].mirror.size_bytes = 0;
        assert!(zero_size.validate().is_err());

        let mut huge_size = base.clone();
        huge_size.models[0].mirror.size_bytes = MAX_ARCHIVE_SIZE_BYTES + 1;
        assert!(huge_size.validate().is_err());

        // 10. Non-finite score
        let mut nan_score = base;
        nan_score.models[0]
            .scores
            .insert(String::from("ents_f"), f64::NAN);
        assert!(nan_score.validate().is_err());
    }

    #[test]
    fn filter_and_resolve_model_select_latest_semver_deterministically() {
        let mut e1 = sample_entry("bg_ud_btb_sm-1.2.0", "bg", "ud_btb_sm", "1.2.0");
        e1.origin = ModelOrigin::Cleanroom;
        e1.tokenizer_backend = TokenizerBackend {
            kind: TokenizerKind::NativeRulePack,
            archetype: TokenizerArchetype::A,
            granularity: None,
            required_features: vec![String::from("lang-bg")],
        };

        let mut e2 = e1.clone();
        e2.id = String::from("bg_ud_btb_sm-1.10.0");
        e2.version = String::from("1.10.0");

        let mut e3 = sample_entry("hu_core_news_md-1.0.0", "hu", "core_news_md", "1.0.0");
        e3.license = String::from("CC-BY-NC-SA-4.0");
        e3.commercial_use = false;

        let mut models = vec![e1, e2, e3];
        models.sort_by(|a, b| a.id.cmp(&b.id));
        let reg = CommunityRegistry {
            schema_version: 1,
            generated_at: String::from("2026-12-31T00:00:00Z"),
            models,
        };
        reg.validate().unwrap();

        // SemVer numeric resolution: 1.10.0 > 1.2.0 (even though "1.10.0" < "1.2.0" lexicographically!)
        let resolved = reg.resolve_model("bg_ud_btb_sm").unwrap();
        assert_eq!(resolved.version, "1.10.0");
        assert_eq!(
            reg.resolve_model("bg_ud_btb_sm-1.2.0").unwrap().version,
            "1.2.0"
        );

        let comm_only = reg.filter(&RegistryFilter::new().with_commercial_only(true));
        assert_eq!(comm_only.len(), 2);
        assert!(comm_only.iter().all(|m| m.lang == "bg"));

        let hu_only = reg.filter(&RegistryFilter::new().with_lang("hu"));
        assert_eq!(hu_only.len(), 1);
        assert_eq!(hu_only[0].id, "hu_core_news_md-1.0.0");
    }
}
