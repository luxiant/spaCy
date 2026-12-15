//! Built-in `@callbacks` implementations and config-section resolvers (`DQ-204`, `DQ-205`).
//!
//! Reuses [`LanguageCallback`] from `spacy-language` for `before_init`, `after_init`, and
//! `before_to_disk`, and provides [`BeforeUpdateCallback`] for `[training] before_update`.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::language::{Language, LanguageCallback, VectorsMetaInfo};
use spacy_ml::{LoadOptions, load_with_options};

// DD:DQ-204 — Reuse LanguageCallback for @callbacks lifecycle hooks and implement spacy.copy_from_base_model.v1 with E872 tokenizer config check.
// DD:DQ-205 — Provide BeforeUpdateCallback preserving the upstream (nlp, epoch, step) training step callback contract.
// DD:DQ-233 — Respect DocTokenizer::is_serializable() when copying tokenizer state in spacy.copy_from_base_model.v1.

type BeforeUpdateFn = Arc<dyn Fn(&mut Language, usize, usize) -> Result<()> + Send + Sync>;

/// Public `Send + Sync` callback wrapper for `[training] before_update` (`DQ-205`).
///
/// Invoked at the start of every training optimization step with `(nlp, epoch, step)`.
#[derive(Clone)]
pub struct BeforeUpdateCallback(BeforeUpdateFn);

impl fmt::Debug for BeforeUpdateCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BeforeUpdateCallback(<fn>)")
    }
}

impl BeforeUpdateCallback {
    /// Wrap a `before_update` callback closure for explicit injection or `RegistryHub` registration.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&mut Language, usize, usize) -> Result<()> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Execute the wrapped `before_update` callback for `(nlp, epoch, step)`.
    pub fn call(&self, nlp: &mut Language, epoch: usize, step: usize) -> Result<()> {
        (self.0)(nlp, epoch, step)
    }
}

/// Construct the built-in `spacy.copy_from_base_model.v1` [`LanguageCallback`] (`DQ-204`).
///
/// Copies the tokenizer (verifying identical `[nlp.tokenizer]` config or returning `E872`) and/or
/// vocabulary from local model directories resolved via [`spacy_ml::load_with_options`] (`E050`/`E053`).
pub fn create_copy_from_base_model(
    tokenizer: Option<PathBuf>,
    vocab: Option<PathBuf>,
) -> Result<LanguageCallback> {
    if let Some(ref tok_path) = tokenizer
        && tok_path.as_os_str().is_empty()
    {
        return Err(SpacyError::Config(String::from(
            "spacy.copy_from_base_model.v1 'tokenizer' path must not be empty",
        )));
    }
    if let Some(ref vocab_path) = vocab
        && vocab_path.as_os_str().is_empty()
    {
        return Err(SpacyError::Config(String::from(
            "spacy.copy_from_base_model.v1 'vocab' path must not be empty",
        )));
    }

    Ok(LanguageCallback::new(move |mut nlp: Language| {
        let mut cached_base: Option<(PathBuf, Language)> = None;

        if let Some(ref tok_path) = tokenizer {
            let base_nlp = load_with_options(tok_path, LoadOptions::default())?;
            let curr_tok_cfg = nlp
                .config()
                .get_section("nlp")
                .ok()
                .and_then(|s| s.get("tokenizer"));
            let base_tok_cfg = base_nlp
                .config()
                .get_section("nlp")
                .ok()
                .and_then(|s| s.get("tokenizer"));
            if curr_tok_cfg != base_tok_cfg {
                return Err(SpacyError::domain(
                    "E872",
                    format!(
                        "Unable to copy tokenizer from base model due to different tokenizer settings: current tokenizer config {curr_tok_cfg:?} does not match base model tokenizer config {base_tok_cfg:?}."
                    ),
                ));
            }
            copy_tokenizer_state(&base_nlp, &mut nlp)?;
            cached_base = Some((tok_path.clone(), base_nlp));
        }

        if let Some(ref vocab_path) = vocab {
            let vocab_bytes = match cached_base {
                Some((ref cached_path, ref base_nlp)) if cached_path == vocab_path => {
                    base_nlp.vocab().to_bytes(&[])?
                }
                _ => {
                    let base_nlp = load_with_options(vocab_path, LoadOptions::default())?;
                    base_nlp.vocab().to_bytes(&[])?
                }
            };
            nlp.vocab().from_bytes(&vocab_bytes, &[])?;
            nlp.meta_mut().vectors = VectorsMetaInfo::from_vocab(nlp.vocab())?;
        }

        Ok(nlp)
    }))
}

fn copy_tokenizer_state(base_nlp: &Language, nlp: &mut Language) -> Result<()> {
    match (
        base_nlp.tokenizer().is_serializable(),
        nlp.tokenizer().is_serializable(),
    ) {
        (true, true) => {
            let tok_bytes = base_nlp.tokenizer().to_bytes(&["vocab"])?;
            nlp.tokenizer_mut().from_bytes(&tok_bytes, &["vocab"])?;
            Ok(())
        }
        (false, false) => Ok(()),
        (base_serializable, current_serializable) => Err(SpacyError::Serialization {
            format: "msgpack",
            message: format!(
                "cannot copy tokenizer state with mismatched serializable status (base is_serializable={base_serializable}, current is_serializable={current_serializable})"
            ),
        }),
    }
}

/// Resolve a [`LanguageCallback`] from an `@callbacks` [`ConfigSection`] using `hub` (`DQ-204`).
pub fn resolve_callback_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<LanguageCallback> {
    if !section.contains_key("@callbacks") {
        return Err(SpacyError::Config(String::from(
            "callback section must declare an '@callbacks' registry key",
        )));
    }
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("callback", ConfigValue::Section(section.clone()));
    let resolved = cfg.resolve(hub)?;
    let cb = resolved
        .get_object_as::<LanguageCallback>("callback")
        .map_err(|err| {
            SpacyError::domain(
                "E914",
                format!("Failed to resolve LanguageCallback from '@callbacks' section: {err}"),
            )
        })?;
    Ok(cb.clone())
}

/// Resolve an optional [`LanguageCallback`] stored at `parent[key]` (`Null` or absent -> `None`).
pub fn resolve_optional_callback(
    parent: &ConfigSection,
    key: &str,
    hub: &RegistryHub,
) -> Result<Option<LanguageCallback>> {
    match parent.get(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Section(sec)) => Ok(Some(resolve_callback_from_section(sec, hub)?)),
        Some(other) => Err(SpacyError::Config(format!(
            "expected callback section or null for '{key}', got {other:?}"
        ))),
    }
}

/// Resolve a [`BeforeUpdateCallback`] from an `@callbacks` [`ConfigSection`] using `hub` (`DQ-205`).
pub fn resolve_before_update_from_section(
    section: &ConfigSection,
    hub: &RegistryHub,
) -> Result<BeforeUpdateCallback> {
    if !section.contains_key("@callbacks") {
        return Err(SpacyError::Config(String::from(
            "before_update callback section must declare an '@callbacks' registry key",
        )));
    }
    let mut cfg = Config::new();
    cfg.root_mut()
        .insert("callback", ConfigValue::Section(section.clone()));
    let resolved = cfg.resolve(hub)?;
    let cb = resolved
        .get_object_as::<BeforeUpdateCallback>("callback")
        .map_err(|err| {
            SpacyError::Config(format!(
                "failed to resolve BeforeUpdateCallback from '@callbacks' section: {err}"
            ))
        })?;
    Ok(cb.clone())
}

/// Resolve an optional [`BeforeUpdateCallback`] stored at `parent[key]` (`Null` or absent -> `None`).
pub fn resolve_optional_before_update_callback(
    parent: &ConfigSection,
    key: &str,
    hub: &RegistryHub,
) -> Result<Option<BeforeUpdateCallback>> {
    match parent.get(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Section(sec)) => Ok(Some(resolve_before_update_from_section(sec, hub)?)),
        Some(other) => Err(SpacyError::Config(format!(
            "expected before_update callback section or null for '{key}', got {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_language::tokenizer::SpecialCaseToken;
    use spacy_ml::blank;

    use crate::registry::builtin_training_registry_hub;

    use super::*;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spacy_training_callbacks_{label}_{}_{id}",
            std::process::id()
        ));
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn callback_types_are_send_sync_and_copy_from_base_model_works() {
        assert_send_sync::<LanguageCallback>();
        assert_send_sync::<BeforeUpdateCallback>();

        let dir = temp_dir("base_model");
        let mut base = blank("en").unwrap();
        base.default_tokenizer_mut()
            .unwrap()
            .add_special_case(
                "rusty!",
                vec![
                    SpecialCaseToken::new("rusty", std::collections::BTreeMap::new()),
                    SpecialCaseToken::new("!", std::collections::BTreeMap::new()),
                ],
            )
            .unwrap();
        base.vocab()
            .set_vector_str("rusty", &[1.0, 2.0, 3.0])
            .unwrap();
        base.to_disk(&dir, &[]).unwrap();

        let hub = builtin_training_registry_hub().unwrap();
        let mut sec = ConfigSection::new();
        sec.insert(
            "@callbacks",
            ConfigValue::String(String::from("spacy.copy_from_base_model.v1")),
        );
        sec.insert(
            "tokenizer",
            ConfigValue::String(dir.to_string_lossy().to_string()),
        );
        sec.insert(
            "vocab",
            ConfigValue::String(dir.to_string_lossy().to_string()),
        );
        let cb = resolve_callback_from_section(&sec, &hub).unwrap();

        let target = blank("en").unwrap();
        let updated = cb.call(target).unwrap();
        let doc = updated.make_doc("rusty!").unwrap();
        assert_eq!(doc.len(), 2);
        assert_eq!(doc.get(0).unwrap().text(), "rusty");
        assert_eq!(
            updated.vocab().get_vector_str("rusty").unwrap(),
            vec![1.0, 2.0, 3.0]
        );

        // Missing path fails with E050.
        let missing_cb =
            create_copy_from_base_model(Some(dir.join("nonexistent_model")), None).unwrap();
        let err = missing_cb.call(blank("en").unwrap()).unwrap_err();
        assert_eq!(err.code(), Some("E050"));

        // Mismatched tokenizer config fails with E872.
        let mut mismatched = blank("en").unwrap();
        if let Some(ConfigValue::Section(nlp_sec)) =
            mismatched.config_mut().root_mut().get_mut("nlp")
        {
            let mut tok_sec = ConfigSection::new();
            tok_sec.insert(
                "@tokenizers",
                ConfigValue::String(String::from("custom.OtherTokenizer.v1")),
            );
            nlp_sec.insert("tokenizer", ConfigValue::Section(tok_sec));
        }
        let err = cb.call(mismatched).unwrap_err();
        assert_eq!(err.code(), Some("E872"));

        // Mismatched serializable status fails with SpacyError::Serialization.
        #[derive(Debug)]
        struct NonSerTok {
            vocab: Arc<spacy_core::vocab::Vocab>,
        }
        impl spacy_language::tokenizer::DocTokenizer for NonSerTok {
            fn tokenize(&self, text: &str) -> Result<spacy_core::tokens::doc::Doc> {
                if text.is_empty() {
                    return Ok(spacy_core::tokens::doc::Doc::new(Arc::clone(&self.vocab)));
                }
                spacy_core::tokens::doc::Doc::from_words(
                    Arc::clone(&self.vocab),
                    &[text],
                    Some(&[false]),
                )
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        let mut non_ser_target = blank("en").unwrap();
        let tv = Arc::clone(non_ser_target.vocab());
        non_ser_target.set_doc_tokenizer(Box::new(NonSerTok { vocab: tv }));
        assert!(matches!(
            cb.call(non_ser_target),
            Err(SpacyError::Serialization { .. })
        ));

        // Direct copy_tokenizer_state: (false, false) skips cleanly, (false, true) errors.
        let mut non_ser_base = blank("en").unwrap();
        let bv = Arc::clone(non_ser_base.vocab());
        non_ser_base.set_doc_tokenizer(Box::new(NonSerTok { vocab: bv }));
        let mut non_ser_dst = blank("en").unwrap();
        let dv = Arc::clone(non_ser_dst.vocab());
        non_ser_dst.set_doc_tokenizer(Box::new(NonSerTok { vocab: dv }));
        copy_tokenizer_state(&non_ser_base, &mut non_ser_dst).unwrap();

        let mut ser_dst = blank("en").unwrap();
        assert!(matches!(
            copy_tokenizer_state(&non_ser_base, &mut ser_dst),
            Err(SpacyError::Serialization { .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
