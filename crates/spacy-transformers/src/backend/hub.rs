//! Optional synchronous Hugging Face Hub client wrapper (`hub` feature).
//!
//! Isolates `hf_hub` completely behind crate-owned types and [`SpacyError`]. Never invoked
//! during default builds or offline CI.

use std::path::PathBuf;

use spacy_infra::error::{Result, SpacyError};

use crate::error::map_hub_err;

// DD:DQ-283 — Gate remote Hugging Face Hub lookups strictly behind the optional `hub` feature.
// DD:DQ-284 — Wrap hf-hub 0.4 sync ureq API without exposing external types or errors.

/// Opaque synchronous Hugging Face Hub downloader (`hub` feature only).
///
/// Isolates `hf-hub` types behind neutral Rust paths and [`SpacyError`].
///
/// # Examples
///
/// ```rust
/// use spacy_transformers::HfHubClient;
///
/// let client = HfHubClient::with_cache_dir(std::env::temp_dir());
/// assert!(format!("{client:?}").contains("HfHubClient"));
/// ```
#[derive(Debug, Clone)]
pub struct HfHubClient {
    cache_dir: Option<PathBuf>,
}

impl Default for HfHubClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HfHubClient {
    /// Construct a client using the default Hugging Face cache directory.
    #[must_use]
    pub const fn new() -> Self {
        Self { cache_dir: None }
    }

    /// Construct a client storing downloaded files under `cache_dir`.
    #[must_use]
    pub fn with_cache_dir(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: Some(cache_dir.into()),
        }
    }

    /// Download (or resolve from local cache) `filename` from Hugging Face model repository `repo_id`.
    pub fn get_model_file(&self, repo_id: &str, filename: &str) -> Result<PathBuf> {
        self.get_model_file_with_revision(repo_id, filename, None)
    }

    /// Download (or resolve from local cache) `filename` from Hugging Face model repository
    /// `repo_id` at an optional `revision` branch/tag/commit.
    pub fn get_model_file_with_revision(
        &self,
        repo_id: &str,
        filename: &str,
        revision: Option<&str>,
    ) -> Result<PathBuf> {
        if repo_id.trim().is_empty() || filename.trim().is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "repo_id and filename must be non-empty",
            )));
        }
        let mut builder = hf_hub::api::sync::ApiBuilder::new();
        if let Some(dir) = &self.cache_dir {
            builder = builder.with_cache_dir(dir.clone());
        }
        let api = builder
            .build()
            .map_err(|err| map_hub_err("initialize hf-hub API client", err))?;
        let repo = match revision {
            Some(rev) if !rev.trim().is_empty() => api.repo(hf_hub::Repo::with_revision(
                repo_id.to_string(),
                hf_hub::RepoType::Model,
                rev.to_string(),
            )),
            _ => api.model(repo_id.to_string()),
        };
        repo.get(filename)
            .map_err(|err| map_hub_err("fetch file from Hugging Face Hub", err))
    }
}
