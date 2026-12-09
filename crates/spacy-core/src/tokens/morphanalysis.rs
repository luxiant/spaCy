//! Layer 3 Universal Dependencies morphological analysis wrapper (`MorphAnalysis`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_infra::error::Result;

use crate::morphology::{FEATURE_SEP, FIELD_SEP, VALUE_SEP};
use crate::symbols;
use crate::typedefs::HashId;
use crate::vocab::Vocab;

// DD:DQ-43 — Place MorphAnalysis under spacy_core::tokens::morphanalysis.
// DD:DQ-46 — Provide Layer 3 MorphAnalysis backed by Vocab::morphology.

/// Immutable Layer 3 view of a token's Universal Dependencies morphological features.
#[derive(Debug, Clone)]
pub struct MorphAnalysis {
    vocab: Arc<Vocab>,
    key: HashId,
    features: BTreeMap<String, String>,
}

impl PartialEq for MorphAnalysis {
    fn eq(&self, other: &Self) -> bool {
        self.features == other.features
    }
}

impl Eq for MorphAnalysis {}

impl MorphAnalysis {
    /// Parse, normalize, and intern a UD FEATS string (`"Number=Sing|Case=Nom"`) via `vocab`.
    ///
    /// Empty strings (`""`) and `"_"` produce an empty analysis keyed at [`symbols::UNDERSCORE`].
    pub fn from_str(vocab: Arc<Vocab>, feats: &str) -> Result<Self> {
        let key = vocab.morphology().add(feats)?;
        let pairs = vocab.morphology().get(key)?;
        let features = pairs.into_iter().collect();
        Ok(Self {
            vocab,
            key,
            features,
        })
    }

    /// Normalize and intern a feature map into `vocab`, returning its [`MorphAnalysis`].
    pub fn from_map(vocab: Arc<Vocab>, feats: &BTreeMap<String, String>) -> Result<Self> {
        let key = vocab.morphology().add_map(feats)?;
        let pairs = vocab.morphology().get(key)?;
        let features = pairs.into_iter().collect();
        Ok(Self {
            vocab,
            key,
            features,
        })
    }

    /// Reconstruct a [`MorphAnalysis`] from an interned morphological `key`.
    ///
    /// Keys `0` and [`symbols::UNDERSCORE`] (`456`) produce an empty analysis.
    /// Any other unregistered key returns `SpacyError::Domain` (`E018`).
    pub fn from_key(vocab: Arc<Vocab>, key: HashId) -> Result<Self> {
        let pairs = vocab.morphology().get(key)?;
        let features = pairs.into_iter().collect();
        Ok(Self {
            vocab,
            key,
            features,
        })
    }

    /// Return the interned [`HashId`] for this morphological analysis (`0` or `456` when empty).
    #[must_use]
    pub const fn key(&self) -> HashId {
        self.key
    }

    /// Return a reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return all comma-separated values registered for `field` (empty `Vec` if absent).
    #[must_use]
    pub fn get(&self, field: &str) -> Vec<String> {
        match self.features.get(field) {
            Some(val) => val.split(VALUE_SEP).map(str::to_string).collect(),
            None => Vec::new(),
        }
    }

    /// Return a cloned deterministic `BTreeMap` of normalized `field -> value` pairs.
    #[must_use]
    pub fn to_dict(&self) -> BTreeMap<String, String> {
        self.features.clone()
    }

    /// Return the number of distinct morphological feature keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.features.len()
    }

    /// Return `true` when no morphological features are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Iterate over `(feature, value)` pairs in deterministic sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.features.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Return `true` if `key` represents an explicitly empty or unset morphological analysis.
    #[must_use]
    pub const fn is_empty_key(key: HashId) -> bool {
        key == 0 || key == symbols::UNDERSCORE
    }
}

impl fmt::Display for MorphAnalysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.features.is_empty() {
            return Ok(());
        }
        let mut first = true;
        for (k, v) in &self.features {
            if !first {
                write!(f, "{FEATURE_SEP}")?;
            }
            first = false;
            write!(f, "{k}{FIELD_SEP}{v}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morph_analysis_parse_multi_value_empty_and_display() {
        let vocab = Arc::new(Vocab::new());

        let m = MorphAnalysis::from_str(Arc::clone(&vocab), "Number=Sing|Case=Nom,Acc").unwrap();
        assert_eq!(m.len(), 2);
        assert!(!m.is_empty());
        assert_eq!(m.get("Case"), vec!["Acc", "Nom"]);
        assert_eq!(m.get("Number"), vec!["Sing"]);
        assert!(m.get("Tense").is_empty());
        assert_eq!(m.to_string(), "Case=Acc,Nom|Number=Sing");

        let from_k = MorphAnalysis::from_key(Arc::clone(&vocab), m.key()).unwrap();
        assert_eq!(from_k, m);
        assert_eq!(from_k.to_dict(), m.to_dict());

        let empty_zero = MorphAnalysis::from_key(Arc::clone(&vocab), 0).unwrap();
        assert!(empty_zero.is_empty());
        assert_eq!(empty_zero.to_string(), "");

        let empty_underscore = MorphAnalysis::from_str(Arc::clone(&vocab), "_").unwrap();
        assert!(empty_underscore.is_empty());
        assert_eq!(empty_underscore.key(), symbols::UNDERSCORE);
        assert_eq!(empty_underscore.to_string(), "");
        assert_eq!(empty_zero, empty_underscore);

        let err = MorphAnalysis::from_key(Arc::clone(&vocab), 0xdead_beef_cafe).unwrap_err();
        assert_eq!(err.code(), Some("E018"));
    }
}
