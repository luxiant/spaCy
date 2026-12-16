//! Explicit `Vocab`-scoped extension registration for all 6 standard `spacy-llm` `Doc`
//! attributes (`llm_io`, `llm_reply`, `rel`, `sentiment`, `summary`, `translation`) and the
//! strongly-typed [`LlmDocExt`] accessor reading the same single `doc.user_data` storage as
//! dynamic `doc.ext()` (`DQ-339`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, ExtensionTarget, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;

use crate::error::invalid_input_err;
use crate::pipeline::llm::DEFAULT_LLM_IO_ATTR;
use crate::tasks::raw::DEFAULT_RAW_FIELD;
use crate::tasks::rel::{DEFAULT_REL_FIELD, RelationItem, extract_relations_from_doc};
use crate::tasks::sentiment::DEFAULT_SENTIMENT_FIELD;
use crate::tasks::summarization::DEFAULT_SUMMARIZATION_FIELD;
use crate::tasks::translation::DEFAULT_TRANSLATION_FIELD;

// DD:DQ-339 — Provide global-singleton-free Vocab ExtensionRegistry registration for all 6 LLM Doc extensions and single-storage strongly-typed LlmDocExt access preserving DocBin(store_user_data = true) round-trips.

/// Canonical names of the 6 standard `spacy-llm` `Doc` extension attributes.
pub const DEFAULT_LLM_EXTENSION_NAMES: &[&str] = &[
    DEFAULT_LLM_IO_ATTR,
    DEFAULT_RAW_FIELD,
    DEFAULT_REL_FIELD,
    DEFAULT_SENTIMENT_FIELD,
    DEFAULT_SUMMARIZATION_FIELD,
    DEFAULT_TRANSLATION_FIELD,
];

/// Structured prompt/response audit record stored per component name under `doc._.llm_io`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmIoRecord {
    /// Per-shard rendered prompts sent to the backend.
    pub prompt: Vec<String>,
    /// Per-shard raw text responses returned by the backend.
    pub response: Vec<String>,
}

fn validate_extension_name(name: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(invalid_input_err(
            "LLM Doc extension attribute name must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

fn default_value_for_extension(name: &str) -> ExtValue {
    if name == DEFAULT_REL_FIELD {
        ExtValue::Array(Vec::new())
    } else {
        ExtValue::Null
    }
}

/// Explicitly register a single LLM `Doc` extension attribute `name` on `vocab` (`DQ-339`).
///
/// Rejects empty or whitespace-only names with [`spacy_infra::error::SpacyError::InvalidInput`].
/// When `force` is `false` and `name` is already registered on `vocab`, returns `E090`.
pub fn register_llm_extension(vocab: &Vocab, name: &str, force: bool) -> Result<()> {
    validate_extension_name(name)?;
    vocab.set_extension(
        ExtensionTarget::Doc,
        name,
        ExtensionSpec::default_value(default_value_for_extension(name)),
        force,
    )
}

/// Idempotently ensure a single LLM `Doc` extension attribute `name` is registered on `vocab`.
///
/// Rejects empty or whitespace-only names with [`spacy_infra::error::SpacyError::InvalidInput`].
pub fn ensure_llm_extension(vocab: &Vocab, name: &str) -> Result<()> {
    validate_extension_name(name)?;
    if !vocab.has_doc_extension(name)? {
        vocab.set_doc_extension(
            name,
            ExtensionSpec::default_value(default_value_for_extension(name)),
            false,
        )?;
    }
    Ok(())
}

/// Explicitly register all 6 standard `spacy-llm` `Doc` extensions (`llm_io`, `llm_reply`, `rel`,
/// `sentiment`, `summary`, `translation`) on `vocab` (`DQ-339`).
///
/// When `force` is `false`, performs an atomic pre-check so no partial registration occurs on
/// `E090` conflict.
pub fn register_llm_extensions(vocab: &Vocab, force: bool) -> Result<()> {
    if !force {
        for &name in DEFAULT_LLM_EXTENSION_NAMES {
            if vocab.has_doc_extension(name)? {
                return vocab.set_extension(
                    ExtensionTarget::Doc,
                    name,
                    ExtensionSpec::default_value(default_value_for_extension(name)),
                    false,
                );
            }
        }
    }
    for &name in DEFAULT_LLM_EXTENSION_NAMES {
        register_llm_extension(vocab, name, force)?;
    }
    Ok(())
}

/// Idempotently ensure all 6 standard `spacy-llm` `Doc` extensions are registered on `vocab`.
///
/// Safe to invoke repeatedly or on a fresh [`Vocab`] after deserializing a
/// [`spacy_core::tokens::serialize::DocBin`] with `store_user_data = true`.
pub fn ensure_llm_extensions(vocab: &Vocab) -> Result<()> {
    for &name in DEFAULT_LLM_EXTENSION_NAMES {
        ensure_llm_extension(vocab, name)?;
    }
    Ok(())
}

/// Explicitly register `doc._.rel` on `vocab`.
pub fn register_rel_extension(vocab: &Vocab, force: bool) -> Result<()> {
    register_llm_extension(vocab, DEFAULT_REL_FIELD, force)
}

/// Idempotently ensure `doc._.rel` is registered on `vocab`.
pub fn ensure_rel_extension(vocab: &Vocab) -> Result<()> {
    ensure_llm_extension(vocab, DEFAULT_REL_FIELD)
}

/// Explicitly register `doc._.sentiment` (or custom `field`) on `vocab`.
pub fn register_sentiment_extension(vocab: &Vocab, field: &str, force: bool) -> Result<()> {
    register_llm_extension(vocab, field, force)
}

/// Idempotently ensure `doc._.sentiment` (or custom `field`) is registered on `vocab`.
pub fn ensure_sentiment_extension(vocab: &Vocab, field: &str) -> Result<()> {
    ensure_llm_extension(vocab, field)
}

/// Explicitly register `doc._.summary` (or custom `field`) on `vocab`.
pub fn register_summary_extension(vocab: &Vocab, field: &str, force: bool) -> Result<()> {
    register_llm_extension(vocab, field, force)
}

/// Idempotently ensure `doc._.summary` (or custom `field`) is registered on `vocab`.
pub fn ensure_summary_extension(vocab: &Vocab, field: &str) -> Result<()> {
    ensure_llm_extension(vocab, field)
}

/// Explicitly register `doc._.translation` (or custom `field`) on `vocab`.
pub fn register_translation_extension(vocab: &Vocab, field: &str, force: bool) -> Result<()> {
    register_llm_extension(vocab, field, force)
}

/// Idempotently ensure `doc._.translation` (or custom `field`) is registered on `vocab`.
pub fn ensure_translation_extension(vocab: &Vocab, field: &str) -> Result<()> {
    ensure_llm_extension(vocab, field)
}

fn read_opt_string_ext(doc: &Doc, field: &str) -> Result<Option<String>> {
    validate_extension_name(field)?;
    let key = UserDataKey::doc_ext(field);
    match doc.user_data().get(&key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(ExtValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(invalid_input_err(format!(
            "expected String or Null in doc._.{field}, got {other:?}"
        ))),
    }
}

fn parse_string_array(val: Option<&ExtValue>, field: &str) -> Result<Vec<String>> {
    match val {
        None | Some(ExtValue::Null) => Ok(Vec::new()),
        Some(ExtValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ExtValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(invalid_input_err(format!(
                            "expected String element in llm_io.{field}, got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(invalid_input_err(format!(
            "expected Array in llm_io.{field}, got {other:?}"
        ))),
    }
}

/// Strongly-typed `Doc` accessor reading `spacy-llm` extension attributes directly from the same
/// single `doc.user_data` storage used by dynamic `doc.ext()` (`DQ-339`).
pub trait LlmDocExt {
    /// Read recorded per-component prompt/response history from `doc._.llm_io`.
    fn llm_io(&self) -> Result<BTreeMap<String, LlmIoRecord>>;

    /// Read the default `doc._.llm_reply` text.
    fn llm_reply(&self) -> Result<Option<String>>;

    /// Read a custom raw-reply extension field `doc._.<field>`.
    fn llm_reply_for(&self, field: &str) -> Result<Option<String>>;

    /// Read extracted [`RelationItem`] records from `doc._.rel`.
    fn llm_rel(&self) -> Result<Vec<RelationItem>>;

    /// Read extracted [`RelationItem`] records from a custom extension field `doc._.<field>`.
    fn llm_rel_for(&self, field: &str) -> Result<Vec<RelationItem>>;

    /// Read the finite sentiment score from `doc._.sentiment`.
    fn llm_sentiment(&self) -> Result<Option<f64>>;

    /// Read the finite sentiment score from a custom extension field `doc._.<field>`.
    fn llm_sentiment_for(&self, field: &str) -> Result<Option<f64>>;

    /// Read the document summary from `doc._.summary`.
    fn llm_summary(&self) -> Result<Option<String>>;

    /// Read the document summary from a custom extension field `doc._.<field>`.
    fn llm_summary_for(&self, field: &str) -> Result<Option<String>>;

    /// Read the translated document text from `doc._.translation`.
    fn llm_translation(&self) -> Result<Option<String>>;

    /// Read the translated document text from a custom extension field `doc._.<field>`.
    fn llm_translation_for(&self, field: &str) -> Result<Option<String>>;
}

impl LlmDocExt for Doc {
    fn llm_io(&self) -> Result<BTreeMap<String, LlmIoRecord>> {
        let key = UserDataKey::doc_ext(DEFAULT_LLM_IO_ATTR);
        let Some(val) = self.user_data().get(&key) else {
            return Ok(BTreeMap::new());
        };
        match val {
            ExtValue::Null => Ok(BTreeMap::new()),
            ExtValue::Map(root) => {
                let mut out = BTreeMap::new();
                for (comp_name, entry_val) in root {
                    let ExtValue::Map(entry_map) = entry_val else {
                        return Err(invalid_input_err(format!(
                            "expected Map entry for component '{comp_name}' in doc._.llm_io, got {entry_val:?}"
                        )));
                    };
                    let prompt = parse_string_array(entry_map.get("prompt"), "prompt")?;
                    let response = parse_string_array(entry_map.get("response"), "response")?;
                    out.insert(comp_name.clone(), LlmIoRecord { prompt, response });
                }
                Ok(out)
            }
            other => Err(invalid_input_err(format!(
                "expected Map or Null in doc._.llm_io, got {other:?}"
            ))),
        }
    }

    fn llm_reply(&self) -> Result<Option<String>> {
        self.llm_reply_for(DEFAULT_RAW_FIELD)
    }

    fn llm_reply_for(&self, field: &str) -> Result<Option<String>> {
        read_opt_string_ext(self, field)
    }

    fn llm_rel(&self) -> Result<Vec<RelationItem>> {
        self.llm_rel_for(DEFAULT_REL_FIELD)
    }

    fn llm_rel_for(&self, field: &str) -> Result<Vec<RelationItem>> {
        validate_extension_name(field)?;
        extract_relations_from_doc(self, field)
    }

    fn llm_sentiment(&self) -> Result<Option<f64>> {
        self.llm_sentiment_for(DEFAULT_SENTIMENT_FIELD)
    }

    fn llm_sentiment_for(&self, field: &str) -> Result<Option<f64>> {
        validate_extension_name(field)?;
        let key = UserDataKey::doc_ext(field);
        match self.user_data().get(&key) {
            None | Some(ExtValue::Null) => Ok(None),
            Some(ExtValue::Float(v)) if v.is_finite() => Ok(Some(*v)),
            Some(ExtValue::Int(i)) => Ok(Some(*i as f64)),
            Some(other) => Err(invalid_input_err(format!(
                "expected finite Float or Null in doc._.{field}, got {other:?}"
            ))),
        }
    }

    fn llm_summary(&self) -> Result<Option<String>> {
        self.llm_summary_for(DEFAULT_SUMMARIZATION_FIELD)
    }

    fn llm_summary_for(&self, field: &str) -> Result<Option<String>> {
        read_opt_string_ext(self, field)
    }

    fn llm_translation(&self) -> Result<Option<String>> {
        self.llm_translation_for(DEFAULT_TRANSLATION_FIELD)
    }

    fn llm_translation_for(&self, field: &str) -> Result<Option<String>> {
        read_opt_string_ext(self, field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn extensions_register_validate_reject_blank_and_read_single_storage() {
        let vocab = Arc::new(Vocab::new());
        assert!(register_llm_extension(&vocab, "   ", false).is_err());
        assert!(ensure_llm_extension(&vocab, "").is_err());

        register_llm_extensions(&vocab, false).unwrap();
        let dup_err = register_llm_extensions(&vocab, false).unwrap_err();
        assert_eq!(dup_err.code(), Some("E090"));
        ensure_llm_extensions(&vocab).unwrap();

        let mut doc = Doc::from_words(Arc::clone(&vocab), &["Hello", "world"], None).unwrap();
        doc.user_data_mut().insert(
            UserDataKey::doc_ext(DEFAULT_SENTIMENT_FIELD),
            ExtValue::Float(0.75),
        );
        doc.user_data_mut().insert(
            UserDataKey::doc_ext(DEFAULT_SUMMARIZATION_FIELD),
            ExtValue::String(String::from("Greeting.")),
        );
        doc.user_data_mut().insert(
            UserDataKey::doc_ext(DEFAULT_TRANSLATION_FIELD),
            ExtValue::String(String::from("Bonjour le monde")),
        );
        assert_eq!(doc.llm_sentiment().unwrap(), Some(0.75));
        assert_eq!(doc.llm_summary().unwrap().as_deref(), Some("Greeting."));
        assert_eq!(
            doc.llm_translation().unwrap().as_deref(),
            Some("Bonjour le monde")
        );
        assert_eq!(
            doc.ext().get(DEFAULT_SENTIMENT_FIELD).unwrap(),
            ExtValue::Float(0.75)
        );
    }
}
