//! Explicit per-`Vocab` `Doc._.trf_data` extension registration and strongly typed [`TrfDocExt`]
//! sharing a single `Doc::user_data` storage slot (`DQ-291`).

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, ExtensionTarget, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};

use crate::data_classes::TransformerData;

// DD:DQ-291 — Register Doc._.trf_data explicitly in Vocab ExtensionRegistry without global singletons, persist via ExtValue::Bytes for DocBin round-trips, and share storage with TrfDocExt.

/// Default `Doc` extension attribute name matching `spacy_transformers.pipeline_component.DOC_EXT_ATTR`.
pub const DEFAULT_TRF_DATA_ATTR: &str = "trf_data";

fn validate_attr_name(attr_name: &str) -> Result<()> {
    if attr_name.trim().is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "transformer extension attribute name must not be empty or whitespace-only",
        )));
    }
    Ok(())
}

/// Register the `Doc` transformer data extension attribute on `vocab`.
///
/// Rejects empty or whitespace-only `attr_name` with [`SpacyError::InvalidInput`].
/// When `force` is `false` and `attr_name` is already registered on `vocab`, returns `E090`.
pub fn register_trf_extensions(vocab: &Vocab, attr_name: &str, force: bool) -> Result<()> {
    validate_attr_name(attr_name)?;
    vocab.set_extension(
        ExtensionTarget::Doc,
        attr_name,
        ExtensionSpec::default_value(ExtValue::Null),
        force,
    )
}

/// Idempotently ensure the default `"trf_data"` `Doc` extension is registered on `vocab`.
///
/// Safe to invoke repeatedly or on a fresh [`Vocab`] after deserializing a [`spacy_core::DocBin`].
pub fn ensure_trf_extensions(vocab: &Vocab) -> Result<()> {
    ensure_trf_extensions_named(vocab, DEFAULT_TRF_DATA_ATTR)
}

/// Idempotently ensure a custom-named transformer data `Doc` extension is registered on `vocab`.
pub fn ensure_trf_extensions_named(vocab: &Vocab, attr_name: &str) -> Result<()> {
    validate_attr_name(attr_name)?;
    if !vocab.has_doc_extension(attr_name)? {
        vocab.set_doc_extension(
            attr_name,
            ExtensionSpec::default_value(ExtValue::Null),
            false,
        )?;
    }
    Ok(())
}

/// Strongly typed extension trait accessing [`TransformerData`] directly from the same
/// `Doc::user_data` slot used by dynamic `doc.ext().get("trf_data")` (`DQ-291`).
pub trait TrfDocExt {
    /// Read [`TransformerData`] from the default `"trf_data"` slot (returning `None` if unset or `Null`).
    fn trf_data(&self) -> Result<Option<TransformerData>>;

    /// Read [`TransformerData`] from a custom `attr_name` slot.
    fn trf_data_named(&self, attr_name: &str) -> Result<Option<TransformerData>>;

    /// Write [`TransformerData`] into the default `"trf_data"` slot as `ExtValue::Bytes`.
    fn set_trf_data(&mut self, data: TransformerData) -> Result<()>;

    /// Write [`TransformerData`] into a custom `attr_name` slot as `ExtValue::Bytes`.
    fn set_trf_data_named(&mut self, attr_name: &str, data: TransformerData) -> Result<()>;

    /// Clear the default `"trf_data"` slot from `Doc::user_data`.
    fn clear_trf_data(&mut self) -> Result<()>;

    /// Clear a custom `attr_name` slot from `Doc::user_data`.
    fn clear_trf_data_named(&mut self, attr_name: &str) -> Result<()>;
}

impl TrfDocExt for Doc {
    fn trf_data(&self) -> Result<Option<TransformerData>> {
        self.trf_data_named(DEFAULT_TRF_DATA_ATTR)
    }

    fn trf_data_named(&self, attr_name: &str) -> Result<Option<TransformerData>> {
        validate_attr_name(attr_name)?;
        if !self.vocab().has_doc_extension(attr_name)? {
            return Err(SpacyError::domain(
                "E046",
                format!("Can't retrieve unregistered extension attribute '{attr_name}' on Doc."),
            ));
        }
        let key = UserDataKey::doc_ext(attr_name);
        match self.user_data().get(&key) {
            None | Some(ExtValue::Null) => Ok(None),
            Some(ExtValue::Bytes(bytes)) => Ok(Some(TransformerData::from_bytes(bytes)?)),
            Some(other) => Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "expected ExtValue::Bytes for Doc extension '{attr_name}', got {other:?}"
                ),
            }),
        }
    }

    fn set_trf_data(&mut self, data: TransformerData) -> Result<()> {
        self.set_trf_data_named(DEFAULT_TRF_DATA_ATTR, data)
    }

    fn set_trf_data_named(&mut self, attr_name: &str, data: TransformerData) -> Result<()> {
        validate_attr_name(attr_name)?;
        if !self.vocab().has_doc_extension(attr_name)? {
            return Err(SpacyError::domain(
                "E047",
                format!(
                    "Can't assign a value to unregistered extension attribute '{attr_name}' on Doc."
                ),
            ));
        }
        let bytes = data.to_bytes()?;
        self.user_data_mut()
            .insert(UserDataKey::doc_ext(attr_name), ExtValue::Bytes(bytes));
        Ok(())
    }

    fn clear_trf_data(&mut self) -> Result<()> {
        self.clear_trf_data_named(DEFAULT_TRF_DATA_ATTR)
    }

    fn clear_trf_data_named(&mut self, attr_name: &str) -> Result<()> {
        validate_attr_name(attr_name)?;
        self.user_data_mut()
            .remove(&UserDataKey::doc_ext(attr_name));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use spacy_core::tokens::serialize::{DEFAULT_DOCBIN_ATTRS, DocBin};

    #[test]
    fn trf_extensions_share_single_storage_and_roundtrip_docbin() {
        let vocab = Arc::new(Vocab::new());
        assert!(register_trf_extensions(&vocab, "   ", false).is_err());

        register_trf_extensions(&vocab, DEFAULT_TRF_DATA_ATTR, false).unwrap();
        // Duplicate without force fails with E090
        let dup = register_trf_extensions(&vocab, DEFAULT_TRF_DATA_ATTR, false).unwrap_err();
        assert_eq!(dup.code(), Some("E090"));
        // ensure_trf_extensions is idempotent
        ensure_trf_extensions(&vocab).unwrap();

        let mut doc = Doc::from_words(Arc::clone(&vocab), &["hello", "world"], None).unwrap();
        assert_eq!(doc.trf_data().unwrap(), None);

        let trf = TransformerData::zeros(2, 4).unwrap();
        doc.set_trf_data(trf.clone()).unwrap();

        // Single storage: dynamic doc.ext().get("trf_data") returns the same ExtValue::Bytes
        let raw = doc.ext().get(DEFAULT_TRF_DATA_ATTR).unwrap();
        assert!(matches!(raw, ExtValue::Bytes(_)));
        assert_eq!(doc.trf_data().unwrap(), Some(trf.clone()));

        // DocBin(store_user_data = true) roundtrip into a fresh Vocab
        let mut db = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
        db.add(&doc).unwrap();
        let bytes = db.to_bytes().unwrap();

        let fresh_vocab = Arc::new(Vocab::new());
        ensure_trf_extensions(&fresh_vocab).unwrap();
        let db2 = DocBin::from_bytes(&bytes).unwrap();
        let docs2 = db2.get_docs(fresh_vocab).unwrap();
        assert_eq!(docs2.len(), 1);
        assert_eq!(docs2[0].trf_data().unwrap(), Some(trf));

        // Clear removes stored payload
        doc.clear_trf_data().unwrap();
        assert_eq!(doc.trf_data().unwrap(), None);
    }
}
