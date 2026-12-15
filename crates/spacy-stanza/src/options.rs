//! Neutral configuration options and download policy types for [`crate::StanzaTokenizer`].

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-245 — Expose neutral StanzaDownloadMethod and StanzaOptions without leaking stanza_resf types.

/// Policy controlling whether `stanza-resf` reuses cached resources or fetches remote artifacts.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StanzaDownloadMethod {
    /// Never perform network access; fail if required models are not cached locally.
    None,
    /// Reuse existing local `resources.json` and cached models, downloading only missing files.
    #[default]
    ReuseResources,
    /// Fetch the latest `resources.json` and download any outdated or missing models.
    DownloadResources,
}

impl StanzaDownloadMethod {
    /// Return the canonical lowercase `snake_case` string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ReuseResources => "reuse_resources",
            Self::DownloadResources => "download_resources",
        }
    }

    pub(crate) const fn to_stanza(self) -> stanza_resf::DownloadMethod {
        match self {
            Self::None => stanza_resf::DownloadMethod::None,
            Self::ReuseResources => stanza_resf::DownloadMethod::ReuseResources,
            Self::DownloadResources => stanza_resf::DownloadMethod::DownloadResources,
        }
    }

    pub(crate) fn from_stanza(method: stanza_resf::DownloadMethod) -> Self {
        match method {
            stanza_resf::DownloadMethod::None => Self::None,
            stanza_resf::DownloadMethod::ReuseResources => Self::ReuseResources,
            stanza_resf::DownloadMethod::DownloadResources => Self::DownloadResources,
            _ => Self::ReuseResources,
        }
    }
}

impl fmt::Display for StanzaDownloadMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for StanzaDownloadMethod {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "reuse_resources" => Ok(Self::ReuseResources),
            "download_resources" => Ok(Self::DownloadResources),
            other => Err(SpacyError::InvalidInput(format!(
                "unknown StanzaDownloadMethod '{other}'; expected 'none', 'reuse_resources', or 'download_resources'"
            ))),
        }
    }
}

/// Neutral configuration options for loading or downloading a Stanza pipeline.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StanzaOptions {
    /// Target language code (for example `"en"` or `"es"`).
    pub lang: String,
    /// Optional local Stanza resources directory override.
    pub dir: Option<PathBuf>,
    /// Optional Stanza model package name (for example `"default"`, `"ewt"`, or `"none"`).
    pub package: Option<String>,
    /// Optional comma-separated processor specification (for example `"tokenize,pos,lemma,depparse,ner"`).
    pub processors: Option<String>,
    /// Treat input text as whitespace-pretokenized lines.
    pub tokenize_pretokenized: bool,
    /// Resource caching and download policy (defaults to [`StanzaDownloadMethod::ReuseResources`]).
    pub download_method: StanzaDownloadMethod,
}

impl StanzaOptions {
    /// Create [`StanzaOptions`] for `lang` with default settings (`download_method = ReuseResources`).
    #[must_use]
    pub fn new(lang: impl Into<String>) -> Self {
        Self {
            lang: lang.into(),
            dir: None,
            package: None,
            processors: None,
            tokenize_pretokenized: false,
            download_method: StanzaDownloadMethod::default(),
        }
    }

    /// Override the local Stanza resources directory.
    #[must_use]
    pub fn with_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = Some(dir.into());
        self
    }

    /// Set the Stanza package specifier.
    #[must_use]
    pub fn with_package(mut self, package: impl Into<String>) -> Self {
        self.package = Some(package.into());
        self
    }

    /// Set the comma-separated Stanza processor list.
    #[must_use]
    pub fn with_processors(mut self, processors: impl Into<String>) -> Self {
        self.processors = Some(processors.into());
        self
    }

    /// Enable or disable pretokenized input handling.
    #[must_use]
    pub const fn with_tokenize_pretokenized(mut self, tokenize_pretokenized: bool) -> Self {
        self.tokenize_pretokenized = tokenize_pretokenized;
        self
    }

    /// Set the resource download policy.
    #[must_use]
    pub const fn with_download_method(mut self, download_method: StanzaDownloadMethod) -> Self {
        self.download_method = download_method;
        self
    }
}

/// Neutral summary returned by [`crate::download_model`] without exposing `stanza_resf` types.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StanzaDownloadSummary {
    /// Resolved canonical language code.
    pub lang: String,
    /// Local resources directory used for the download.
    pub model_dir: PathBuf,
    /// Effective download policy applied.
    pub download_method: StanzaDownloadMethod,
    /// Number of verified or downloaded model artifacts.
    pub artifact_count: usize,
    /// Total bytes downloaded over the network (`0` when served from cache).
    pub total_downloaded_bytes: u64,
}
