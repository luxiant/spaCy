//! Neutral configuration options for [`crate::UDPipeTokenizer`].

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

// DD:DQ-241 — Expose neutral UDPipeOptions without leaking udpipe_resf configuration types.

/// Configuration options controlling [`crate::UDPipeTokenizer`] inference and pipeline loading.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UDPipeOptions {
    /// Optional path to a local `.udpipe` or `.udpipe2` model file.
    pub model_path: Option<PathBuf>,
    /// Enable POS, morphological feature, and lemma annotation.
    pub tag: bool,
    /// Enable syntactic dependency parsing (`HEAD` and `DEPREL`).
    pub parse: bool,
    /// Treat input text as whitespace-pretokenized lines (`horizontal` format).
    pub pretokenized: bool,
}

impl Default for UDPipeOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl UDPipeOptions {
    /// Create default options (`tag = true`, `parse = true`, `pretokenized = false`, no `model_path`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            model_path: None,
            tag: true,
            parse: true,
            pretokenized: false,
        }
    }

    /// Set the local `.udpipe` or `.udpipe2` model file path.
    #[must_use]
    pub fn with_model_path(mut self, model_path: impl Into<PathBuf>) -> Self {
        self.model_path = Some(model_path.into());
        self
    }

    /// Enable or disable POS/morphology/lemma tagging.
    #[must_use]
    pub const fn with_tag(mut self, tag: bool) -> Self {
        self.tag = tag;
        self
    }

    /// Enable or disable dependency parsing.
    #[must_use]
    pub const fn with_parse(mut self, parse: bool) -> Self {
        self.parse = parse;
        self
    }

    /// Enable or disable whitespace-pretokenized line input mode.
    #[must_use]
    pub const fn with_pretokenized(mut self, pretokenized: bool) -> Self {
        self.pretokenized = pretokenized;
        self
    }
}
