//! Rule-based sentence boundary detector (`Sentencizer`) matching `spacy/pipeline/sentencizer.pyx` (`DQ-99`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::Doc;
use spacy_core::util::ensure_path;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads, read_json, write_json};
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};

// DD:DQ-99 — Implement deterministic Sentencizer with BTreeSet punct_chars, overwrite policy, cfg sync, and exclude serialization.
// DD:DQ-41 — Follow exclude-filtered serialization semantics.
// DD:DQ-72 — Implement object-safe Pipe: Send + Sync with &self inference and &mut self configuration.

/// Default 128 sentence-ending punctuation characters ported verbatim from `Sentencizer.default_punct_chars`.
pub const DEFAULT_PUNCT_CHARS: &[&str] = &[
    "!",
    ".",
    "?",
    "\u{0589}",
    "\u{061F}",
    "\u{06D4}",
    "\u{0700}",
    "\u{0701}",
    "\u{0702}",
    "\u{07F9}",
    "\u{0964}",
    "\u{0965}",
    "\u{104A}",
    "\u{104B}",
    "\u{1362}",
    "\u{1367}",
    "\u{1368}",
    "\u{166E}",
    "\u{1735}",
    "\u{1736}",
    "\u{1803}",
    "\u{1809}",
    "\u{1944}",
    "\u{1945}",
    "\u{1AA8}",
    "\u{1AA9}",
    "\u{1AAA}",
    "\u{1AAB}",
    "\u{1B5A}",
    "\u{1B5B}",
    "\u{1B5E}",
    "\u{1B5F}",
    "\u{1C3B}",
    "\u{1C3C}",
    "\u{1C7E}",
    "\u{1C7F}",
    "\u{203C}",
    "\u{203D}",
    "\u{2047}",
    "\u{2048}",
    "\u{2049}",
    "\u{2E2E}",
    "\u{2E3C}",
    "\u{A4FF}",
    "\u{A60E}",
    "\u{A60F}",
    "\u{A6F3}",
    "\u{A6F7}",
    "\u{A876}",
    "\u{A877}",
    "\u{A8CE}",
    "\u{A8CF}",
    "\u{A92F}",
    "\u{A9C8}",
    "\u{A9C9}",
    "\u{AA5D}",
    "\u{AA5E}",
    "\u{AA5F}",
    "\u{AAF0}",
    "\u{AAF1}",
    "\u{ABEB}",
    "\u{FE52}",
    "\u{FE56}",
    "\u{FE57}",
    "\u{FF01}",
    "\u{FF0E}",
    "\u{FF1F}",
    "\u{10A56}",
    "\u{10A57}",
    "\u{11047}",
    "\u{11048}",
    "\u{110BE}",
    "\u{110BF}",
    "\u{110C0}",
    "\u{110C1}",
    "\u{11141}",
    "\u{11142}",
    "\u{11143}",
    "\u{111C5}",
    "\u{111C6}",
    "\u{111CD}",
    "\u{111DE}",
    "\u{111DF}",
    "\u{11238}",
    "\u{11239}",
    "\u{1123B}",
    "\u{1123C}",
    "\u{112A9}",
    "\u{1144B}",
    "\u{1144C}",
    "\u{115C2}",
    "\u{115C3}",
    "\u{115C9}",
    "\u{115CA}",
    "\u{115CB}",
    "\u{115CC}",
    "\u{115CD}",
    "\u{115CE}",
    "\u{115CF}",
    "\u{115D0}",
    "\u{115D1}",
    "\u{115D2}",
    "\u{115D3}",
    "\u{115D4}",
    "\u{115D5}",
    "\u{115D6}",
    "\u{115D7}",
    "\u{11641}",
    "\u{11642}",
    "\u{1173C}",
    "\u{1173D}",
    "\u{1173E}",
    "\u{11A42}",
    "\u{11A43}",
    "\u{11A9B}",
    "\u{11A9C}",
    "\u{11C41}",
    "\u{11C42}",
    "\u{16A6E}",
    "\u{16A6F}",
    "\u{16AF5}",
    "\u{16B37}",
    "\u{16B38}",
    "\u{16B44}",
    "\u{1BC9F}",
    "\u{1DA88}",
    "\u{FF61}",
    "\u{3002}",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SentencizerWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    punct_chars: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    overwrite: Option<bool>,
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

/// Rule-based sentence segmentation pipeline component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sentencizer {
    name: String,
    punct_chars: BTreeSet<String>,
    overwrite: bool,
}

impl Sentencizer {
    /// Return the default 128 sentence-ending punctuation strings as a deterministic [`BTreeSet`].
    #[must_use]
    pub fn default_punct_chars() -> BTreeSet<String> {
        DEFAULT_PUNCT_CHARS
            .iter()
            .map(|&s| String::from(s))
            .collect()
    }

    /// Create a [`Sentencizer`] with default punctuation characters and `overwrite = false`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            punct_chars: Self::default_punct_chars(),
            overwrite: false,
        }
    }

    /// Create a [`Sentencizer`] with explicit optional punctuation overrides and `overwrite` flag.
    ///
    /// Passing `None` or an empty slice for `punct_chars` uses [`Self::default_punct_chars`],
    /// matching Python spaCy's `if punct_chars: ... else: self.default_punct_chars`.
    #[must_use]
    pub fn with_options<I, S>(
        name: impl Into<String>,
        punct_chars: Option<I>,
        overwrite: bool,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let chars: BTreeSet<String> = match punct_chars {
            Some(iter) => {
                let collected: BTreeSet<String> = iter.into_iter().map(Into::into).collect();
                if collected.is_empty() {
                    Self::default_punct_chars()
                } else {
                    collected
                }
            }
            None => Self::default_punct_chars(),
        };
        Self {
            name: name.into(),
            punct_chars: chars,
            overwrite,
        }
    }

    /// Return the configured sentence-ending punctuation set.
    #[must_use]
    pub fn punct_chars(&self) -> &BTreeSet<String> {
        &self.punct_chars
    }

    /// Replace the configured sentence-ending punctuation set.
    pub fn set_punct_chars<I, S>(&mut self, punct_chars: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.punct_chars = punct_chars.into_iter().map(Into::into).collect();
    }

    /// Return whether existing `sent_start` annotations are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Update the `overwrite` policy.
    pub fn set_overwrite(&mut self, overwrite: bool) {
        self.overwrite = overwrite;
    }

    /// Predict sentence start booleans for a single [`Doc`] without mutating it.
    #[must_use]
    pub fn predict_doc(&self, doc: &Doc) -> Vec<bool> {
        let len = doc.len();
        if len == 0 {
            return Vec::new();
        }
        let mut guesses = vec![false; len];
        let mut start = 0_usize;
        let mut seen_period = false;
        guesses[0] = true;

        for token in doc.iter() {
            let is_in_punct_chars = self.punct_chars.contains(token.text());
            if seen_period && !token.is_punct() && !is_in_punct_chars {
                guesses[start] = true;
                start = token.i();
                seen_period = false;
            } else if is_in_punct_chars {
                seen_period = true;
            }
        }
        if start < len {
            guesses[start] = true;
        }
        guesses
    }

    /// Predict sentence start booleans for a batch of [`Doc`] references without mutating them.
    #[must_use]
    pub fn predict(&self, docs: &[&Doc]) -> Vec<Vec<bool>> {
        docs.iter().map(|doc| self.predict_doc(doc)).collect()
    }

    /// Apply precomputed sentence-start predictions to a single [`Doc`].
    ///
    /// Preserves existing non-unset `sent_start` values when `self.overwrite == false`,
    /// and propagates `E043` when writing `sent_start` on a dependency-parsed document.
    pub fn set_doc_annotations(&self, doc: &mut Doc, guesses: &[bool]) -> Result<()> {
        if guesses.len() != doc.len() {
            return Err(SpacyError::InvalidInput(format!(
                "sentencizer guesses length ({}) does not match Doc length ({})",
                guesses.len(),
                doc.len()
            )));
        }
        for (j, &is_start) in guesses.iter().enumerate() {
            let is_unset = doc.get(j).and_then(|t| t.is_sent_start()).is_none();
            if is_unset || self.overwrite {
                let mut tok_mut = doc.token_mut(j).ok_or_else(|| {
                    SpacyError::Internal(format!("token index {j} out of bounds in Sentencizer"))
                })?;
                tok_mut.set_sent_start(Some(is_start))?;
            }
        }
        Ok(())
    }

    /// Apply precomputed sentence-start predictions to a batch of mutable [`Doc`] instances.
    pub fn set_annotations(&self, docs: &mut [Doc], batch_guesses: &[Vec<bool>]) -> Result<()> {
        if docs.len() != batch_guesses.len() {
            return Err(SpacyError::InvalidInput(format!(
                "sentencizer batch guesses length ({}) does not match docs length ({})",
                batch_guesses.len(),
                docs.len()
            )));
        }
        for (doc, guesses) in docs.iter_mut().zip(batch_guesses.iter()) {
            self.set_doc_annotations(doc, guesses)?;
        }
        Ok(())
    }

    fn to_wire(&self, exclude: &[&str]) -> SentencizerWire {
        let punct_chars = if is_excluded("punct_chars", exclude) {
            None
        } else {
            Some(self.punct_chars.iter().cloned().collect())
        };
        let overwrite = if is_excluded("overwrite", exclude) {
            None
        } else {
            Some(self.overwrite)
        };
        SentencizerWire {
            punct_chars,
            overwrite,
        }
    }

    fn apply_wire(&mut self, wire: SentencizerWire, exclude: &[&str]) {
        if !is_excluded("punct_chars", exclude)
            && let Some(chars) = wire.punct_chars
        {
            self.punct_chars = chars.into_iter().collect();
        }
        if !is_excluded("overwrite", exclude)
            && let Some(overwrite) = wire.overwrite
        {
            self.overwrite = overwrite;
        }
    }
}

impl Pipe for Sentencizer {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        let guesses = self.predict_doc(doc);
        self.set_doc_annotations(doc, &guesses)
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let refs: Vec<&Doc> = docs.iter().collect();
        let guesses = self.predict(&refs);
        self.set_annotations(docs, &guesses)
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        let chars: Vec<ConfigValue> = self
            .punct_chars
            .iter()
            .cloned()
            .map(ConfigValue::String)
            .collect();
        sec.insert("punct_chars", ConfigValue::Array(chars));
        sec.insert("overwrite", ConfigValue::Bool(self.overwrite));
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let wire = self.to_wire(exclude);
        msgpack_dumps(&wire)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let wire: SentencizerWire = msgpack_loads(bytes)?;
        self.apply_wire(wire, exclude);
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dest = ensure_path(path);
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        let wire = self.to_wire(exclude);
        write_json(&dest, &wire)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let src = ensure_path(path);
        let actual = if src.is_file() {
            src
        } else {
            let fallback = src.with_extension("json");
            if fallback.is_file() { fallback } else { src }
        };
        let wire: SentencizerWire = read_json(&actual)?;
        self.apply_wire(wire, exclude);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Build the canonical [`FactoryMeta`] for `"sentencizer"`.
#[must_use]
pub fn sentencizer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("punct_chars", ConfigValue::Null);
    default_cfg.insert("overwrite", ConfigValue::Bool(false));

    let mut weights = BTreeMap::new();
    weights.insert(String::from("sents_f"), Some(1.0));
    weights.insert(String::from("sents_p"), Some(0.0));
    weights.insert(String::from("sents_r"), Some(0.0));

    FactoryMeta::new("sentencizer")
        .with_assigns(["token.is_sent_start", "doc.sents"])
        .with_default_config(default_cfg)
        .with_default_score_weights(weights)
}

/// Register the `"sentencizer"` factory in `registry`.
pub fn register_sentencizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("sentencizer", sentencizer_factory_meta(), |ctx| {
        let overwrite = match ctx.pipe_cfg().get("overwrite") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for sentencizer.overwrite, found {other:?}"
                )));
            }
        };
        let punct_chars: Option<Vec<String>> = match ctx.pipe_cfg().get("punct_chars") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        ConfigValue::String(s) => out.push(s.clone()),
                        other => {
                            return Err(SpacyError::Config(format!(
                                "expected string in sentencizer.punct_chars, found {other:?}"
                            )));
                        }
                    }
                }
                Some(out)
            }
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected array of strings or null for sentencizer.punct_chars, found {other:?}"
                )));
            }
        };
        Ok(Box::new(Sentencizer::with_options(
            ctx.name(),
            punct_chars,
            overwrite,
        )))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_core::vocab::Vocab;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn sentencizer_segments_consecutive_punct_quotes_empty_single_and_overwrite() {
        assert_send_sync::<Sentencizer>();
        assert_eq!(DEFAULT_PUNCT_CHARS.len(), 128);
        assert_eq!(Sentencizer::default_punct_chars().len(), 128);

        let vocab = Arc::new(Vocab::new());
        let sent = Sentencizer::new("sentencizer");
        assert!(!sent.is_trainable());
        assert!(sent.is_serializable());

        // Empty and single-token documents.
        let mut empty_doc = Doc::new(Arc::clone(&vocab));
        sent.call(&mut empty_doc).unwrap();
        assert!(empty_doc.is_empty());

        let mut single_doc = Doc::from_words(Arc::clone(&vocab), &["Hi"], None).unwrap();
        sent.call(&mut single_doc).unwrap();
        assert_eq!(single_doc.get(0).unwrap().is_sent_start(), Some(true));

        // Consecutive punctuation & closing quote stay attached to previous sentence.
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["\"", "Nice", "!", "\"", "Hello", "!", ".", "Test", "."],
            None,
        )
        .unwrap();
        sent.call(&mut doc).unwrap();
        let starts: Vec<Option<bool>> = doc.iter().map(|t| t.is_sent_start()).collect();
        assert_eq!(
            starts,
            vec![
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                Some(true),
                Some(false),
            ]
        );
        assert_eq!(doc.sents().unwrap().len(), 3);

        // overwrite = false preserves pre-existing boundaries; overwrite = true replaces them.
        let mut doc2 =
            Doc::from_words(Arc::clone(&vocab), &["Hello", ".", "World", "."], None).unwrap();
        doc2.token_mut(2)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        sent.call(&mut doc2).unwrap();
        assert_eq!(doc2.get(2).unwrap().is_sent_start(), Some(false));

        let sent_over = Sentencizer::with_options("sentencizer", None::<Vec<&str>>, true);
        sent_over.call(&mut doc2).unwrap();
        assert_eq!(doc2.get(2).unwrap().is_sent_start(), Some(true));

        // Parsed document (DEP present) returns E043 when writing sent_start.
        let mut parsed =
            Doc::from_words(Arc::clone(&vocab), &["Hello", ".", "World"], None).unwrap();
        parsed.token_mut(0).unwrap().set_dep_str("ROOT").unwrap();
        parsed.token_mut(1).unwrap().set_dep_str("punct").unwrap();
        parsed.token_mut(2).unwrap().set_dep_str("dep").unwrap();
        assert_eq!(sent.call(&mut parsed).unwrap_err().code(), Some("E043"));
    }

    #[test]
    fn sentencizer_roundtrips_bytes_disk_exclude_and_json_fallback() {
        let sent = Sentencizer::with_options("sentencizer", Some([".", "!"]), true);
        let bytes = sent.to_bytes(&[]).unwrap();

        let mut restored = Sentencizer::new("sentencizer");
        restored.from_bytes(&bytes, &["overwrite"]).unwrap();
        assert_eq!(restored.punct_chars().len(), 2);
        assert!(!restored.overwrite());

        restored.from_bytes(&bytes, &[]).unwrap();
        assert!(restored.overwrite());

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("spacy_rules_sent_{}_{id}", std::process::id()));
        sent.to_disk(&base, &[]).unwrap();
        assert!(base.is_file());

        let mut from_direct = Sentencizer::new("sentencizer");
        from_direct.from_disk(&base, &[]).unwrap();
        assert_eq!(from_direct, sent);

        // Upstream .json suffix fallback when calling from_disk(base_without_ext).
        let json_path = base.with_extension("json");
        fs::rename(&base, &json_path).unwrap();
        let mut from_fallback = Sentencizer::new("sentencizer");
        from_fallback.from_disk(&base, &[]).unwrap();
        assert_eq!(from_fallback, sent);

        let _ = fs::remove_file(&json_path);
    }
}
