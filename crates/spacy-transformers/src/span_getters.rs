//! Five-variant [`SpanGetter`] matching `spacy_transformers/span_getters.py` remainder window
//! boundaries, `E030` sentence validation, and `RegistryHub` resolution (`DQ-289`).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

// DD:DQ-289 — Implement five-variant SpanGetter (DocSpans, SentSpans E030, StridedSpans remainder formula, Registered, non-serializable Custom).

/// Concrete token-index slice extracted from a specific [`Doc`] in a batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanRecord {
    /// Zero-based index of the owning `Doc` in the input batch.
    pub doc_index: usize,
    /// Zero-based index of this span within its owning `Doc`.
    pub span_index: usize,
    /// Inclusive start token index in the owning `Doc`.
    pub start: usize,
    /// Exclusive end token index in the owning `Doc`.
    pub end: usize,
    /// Exact surface text of `doc[start..end]`.
    pub text: String,
}

impl SpanRecord {
    /// Return the number of spaCy tokens covered by this span.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` when this span covers zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Object-safe, thread-safe callback extracting per-document [`SpanRecord`] lists.
pub type SpanGetterFunc = Arc<dyn Fn(&[Doc]) -> Result<Vec<Vec<SpanRecord>>> + Send + Sync>;

/// Five-variant span getter matching `DQ-64`/`DQ-104`/`DQ-136`/`DQ-273`/`DQ-289`.
#[derive(Clone)]
pub enum SpanGetter {
    /// Use the entire document as a single span (`spacy-transformers.doc_spans.v1`).
    DocSpans,
    /// Split each document into sentence spans (`spacy-transformers.sent_spans.v1`; returns `E030` if unset).
    SentSpans,
    /// Split each document into overlapping strided windows (`spacy-transformers.strided_spans.v1`).
    StridedSpans {
        /// Maximum number of spaCy tokens per window (`> 0`).
        window: usize,
        /// Token step between consecutive windows (`0 < stride <= window`).
        stride: usize,
    },
    /// Registry-resolved span getter preserving its factory name and config for round-trip serialization.
    Registered {
        /// Registered factory name (e.g., `"spacy-transformers.strided_spans.v1"`).
        name: String,
        /// Serializable factory configuration parameters.
        config: BTreeMap<String, ExtValue>,
        /// Resolved callable implementation.
        func: SpanGetterFunc,
    },
    /// Non-serializable custom Rust callback (rejected with [`SpacyError::Serialization`] on serialize).
    Custom(SpanGetterFunc),
}

impl fmt::Debug for SpanGetter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocSpans => f.write_str("SpanGetter::DocSpans"),
            Self::SentSpans => f.write_str("SpanGetter::SentSpans"),
            Self::StridedSpans { window, stride } => f
                .debug_struct("SpanGetter::StridedSpans")
                .field("window", window)
                .field("stride", stride)
                .finish(),
            Self::Registered { name, config, .. } => f
                .debug_struct("SpanGetter::Registered")
                .field("name", name)
                .field("config", config)
                .finish(),
            Self::Custom(_) => f.write_str("SpanGetter::Custom(<fn>)"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum SpanGetterWire {
    DocSpans,
    SentSpans,
    StridedSpans {
        window: usize,
        stride: usize,
    },
    Registered {
        name: String,
        config: BTreeMap<String, ExtValue>,
    },
}

impl SpanGetter {
    /// Construct a validated [`SpanGetter::StridedSpans`].
    ///
    /// Rejects `window == 0`, `stride == 0`, or `stride > window` with [`SpacyError::InvalidInput`].
    pub fn strided(window: usize, stride: usize) -> Result<Self> {
        validate_strided_params(window, stride)?;
        Ok(Self::StridedSpans { window, stride })
    }

    /// Construct a non-serializable custom [`SpanGetter`].
    #[must_use]
    pub fn custom<F>(func: F) -> Self
    where
        F: Fn(&[Doc]) -> Result<Vec<Vec<SpanRecord>>> + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(func))
    }

    /// Extract per-document [`SpanRecord`] lists from `docs`.
    ///
    /// Empty documents safely yield an empty `Vec<SpanRecord>`.
    pub fn get_spans(&self, docs: &[Doc]) -> Result<Vec<Vec<SpanRecord>>> {
        match self {
            Self::DocSpans => Ok(get_doc_spans(docs)),
            Self::SentSpans => get_sent_spans(docs),
            Self::StridedSpans { window, stride } => get_strided_spans(docs, *window, *stride),
            Self::Registered { func, .. } | Self::Custom(func) => func(docs),
        }
    }

    /// Return `true` if this span getter can be serialized without data loss.
    #[must_use]
    pub const fn is_serializable(&self) -> bool {
        !matches!(self, Self::Custom(_))
    }

    /// Serialize this [`SpanGetter`] to deterministic MessagePack bytes.
    ///
    /// Returns [`SpacyError::Serialization`] for [`SpanGetter::Custom`] to prevent silent callback loss.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let wire = match self {
            Self::DocSpans => SpanGetterWire::DocSpans,
            Self::SentSpans => SpanGetterWire::SentSpans,
            Self::StridedSpans { window, stride } => {
                validate_strided_params(*window, *stride)?;
                SpanGetterWire::StridedSpans {
                    window: *window,
                    stride: *stride,
                }
            }
            Self::Registered { name, config, .. } => SpanGetterWire::Registered {
                name: name.clone(),
                config: config.clone(),
            },
            Self::Custom(_) => {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from(
                        "SpanGetter::Custom cannot be serialized; register a named factory in RegistryHub instead",
                    ),
                });
            }
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize a [`SpanGetter`] from MessagePack bytes, resolving [`SpanGetter::Registered`]
    /// via `hub` when provided.
    pub fn from_bytes(bytes: &[u8], hub: Option<&RegistryHub>) -> Result<Self> {
        let wire: SpanGetterWire = msgpack_loads(bytes)?;
        match wire {
            SpanGetterWire::DocSpans => Ok(Self::DocSpans),
            SpanGetterWire::SentSpans => Ok(Self::SentSpans),
            SpanGetterWire::StridedSpans { window, stride } => Self::strided(window, stride),
            SpanGetterWire::Registered { name, config } => {
                let Some(registry) = hub else {
                    return Err(SpacyError::Registry(format!(
                        "cannot deserialize registered SpanGetter '{name}' without a RegistryHub"
                    )));
                };
                resolve_registered_span_getter(registry, &name, &config)
            }
        }
    }
}

/// Validate `window > 0`, `stride > 0`, and `stride <= window`.
pub fn validate_strided_params(window: usize, stride: usize) -> Result<()> {
    if window == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "StridedSpans window must be > 0, got 0",
        )));
    }
    if stride == 0 {
        return Err(SpacyError::InvalidInput(String::from(
            "StridedSpans stride must be > 0, got 0",
        )));
    }
    if stride > window {
        return Err(SpacyError::InvalidInput(format!(
            "StridedSpans stride ({stride}) must be <= window ({window})"
        )));
    }
    Ok(())
}

/// Extract one whole-document span per non-empty `Doc` (empty `Doc` produces `vec![]`).
#[must_use]
pub fn get_doc_spans(docs: &[Doc]) -> Vec<Vec<SpanRecord>> {
    docs.iter()
        .enumerate()
        .map(|(doc_index, doc)| {
            if doc.is_empty() {
                Vec::new()
            } else {
                vec![SpanRecord {
                    doc_index,
                    span_index: 0,
                    start: 0,
                    end: doc.len(),
                    text: doc.text().to_string(),
                }]
            }
        })
        .collect()
}

/// Extract sentence spans for each `Doc`, returning `E030` if any non-empty `Doc` lacks sentence boundaries.
pub fn get_sent_spans(docs: &[Doc]) -> Result<Vec<Vec<SpanRecord>>> {
    let mut out = Vec::with_capacity(docs.len());
    for (doc_index, doc) in docs.iter().enumerate() {
        if doc.is_empty() {
            out.push(Vec::new());
            continue;
        }
        if !doc.is_sentenced() {
            return Err(SpacyError::domain(
                "E030",
                "Sentence boundaries unset. Add a sentence boundary component (such as 'sentencizer' or 'parser') before using SentSpans.",
            ));
        }
        let sents = doc.sents()?;
        let mut records = Vec::with_capacity(sents.len());
        for (span_index, sent) in sents.into_iter().enumerate() {
            records.push(SpanRecord {
                doc_index,
                span_index,
                start: sent.start(),
                end: sent.end(),
                text: sent.text().to_string(),
            });
        }
        out.push(records);
    }
    Ok(out)
}

/// Extract overlapping strided windows matching `spacy_transformers/span_getters.py::get_strided_spans`
/// 1:1 (including exact remainder tail window boundary).
pub fn get_strided_spans(
    docs: &[Doc],
    window: usize,
    stride: usize,
) -> Result<Vec<Vec<SpanRecord>>> {
    validate_strided_params(window, stride)?;
    let mut out = Vec::with_capacity(docs.len());
    for (doc_index, doc) in docs.iter().enumerate() {
        let doc_len = doc.len();
        if doc_len == 0 {
            out.push(Vec::new());
            continue;
        }
        let mut spans = Vec::new();
        let mut start = 0usize;
        let mut broke = false;
        for _ in 0..(doc_len / stride) {
            let end = (start + window).min(doc_len);
            let text = doc
                .slice(start, end)
                .map(|s| s.text().to_string())
                .unwrap_or_default();
            spans.push(SpanRecord {
                doc_index,
                span_index: spans.len(),
                start,
                end,
                text,
            });
            if start + window >= doc_len {
                broke = true;
                break;
            }
            start += stride;
        }
        if !broke && start < doc_len {
            let text = doc
                .slice(start, doc_len)
                .map(|s| s.text().to_string())
                .unwrap_or_default();
            spans.push(SpanRecord {
                doc_index,
                span_index: spans.len(),
                start,
                end: doc_len,
                text,
            });
        }
        out.push(spans);
    }
    Ok(out)
}

/// Resolve a named span getter from `hub` (checking `"span_getters"` first, then `"misc"`).
pub fn resolve_registered_span_getter(
    hub: &RegistryHub,
    name: &str,
    config: &BTreeMap<String, ExtValue>,
) -> Result<SpanGetter> {
    let mut cfg_section = ConfigSection::new();
    for (k, v) in config {
        cfg_section.insert(k.clone(), ext_to_config_value(v)?);
    }
    let section = ResolvedSection::from_config_section(cfg_section);
    let namespace = if hub.contains("span_getters", name) {
        "span_getters"
    } else if hub.contains("misc", name) {
        "misc"
    } else {
        return Err(SpacyError::Registry(format!(
            "span getter '{name}' is not registered in 'span_getters' or 'misc'"
        )));
    };
    let output = hub.resolve(namespace, name, section)?;
    let getter = output
        .downcast_ref::<SpanGetter>()
        .ok_or_else(|| {
            SpacyError::Registry(format!(
                "registered factory '{name}' in '{namespace}' did not produce a SpanGetter"
            ))
        })?
        .clone();
    match getter {
        SpanGetter::Registered { .. } => Ok(getter),
        other => {
            let cloned = other.clone();
            Ok(SpanGetter::Registered {
                name: name.to_string(),
                config: config.clone(),
                func: Arc::new(move |docs: &[Doc]| cloned.get_spans(docs)),
            })
        }
    }
}

fn ext_to_config_value(val: &ExtValue) -> Result<ConfigValue> {
    match val {
        ExtValue::Null => Ok(ConfigValue::Null),
        ExtValue::Bool(b) => Ok(ConfigValue::Bool(*b)),
        ExtValue::Int(i) => Ok(ConfigValue::Int(*i)),
        ExtValue::Float(f) => Ok(ConfigValue::Float(*f)),
        ExtValue::String(s) => Ok(ConfigValue::String(s.clone())),
        ExtValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(ext_to_config_value(item)?);
            }
            Ok(ConfigValue::Array(out))
        }
        ExtValue::Map(map) => {
            let mut out = ConfigSection::new();
            for (k, v) in map {
                out.insert(k.clone(), ext_to_config_value(v)?);
            }
            Ok(ConfigValue::Section(out))
        }
        ExtValue::Bytes(_) => Err(SpacyError::Config(String::from(
            "cannot convert ExtValue::Bytes into ConfigValue for SpanGetter config",
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::vocab::Vocab;

    fn make_doc(words: &[&str]) -> Doc {
        let vocab = Arc::new(Vocab::new());
        Doc::from_words(vocab, words, None).unwrap()
    }

    #[test]
    fn strided_spans_matches_upstream_spacy_transformers_golden_cases() {
        // Matches spacy-transformers/tests/test_spanners.py exactly:
        // docs of len 1, 4, 6
        let docs = vec![
            make_doc(&["0"]),
            make_doc(&["1", "2", "3", "4"]),
            make_doc(&["5", "6", "7", "8", "9", "a"]),
        ];

        // (window=4, stride=3) -> [[0..1], [0..4], [0..4, 3..6]]
        let r1 = SpanGetter::strided(4, 3).unwrap().get_spans(&docs).unwrap();
        let bounds = |vv: &[Vec<SpanRecord>]| -> Vec<Vec<(usize, usize)>> {
            vv.iter()
                .map(|v| v.iter().map(|s| (s.start, s.end)).collect())
                .collect()
        };
        assert_eq!(
            bounds(&r1),
            vec![vec![(0, 1)], vec![(0, 4)], vec![(0, 4), (3, 6)]]
        );

        // (window=4, stride=4) -> [[0..1], [0..4], [0..4, 4..6]]
        let r2 = SpanGetter::strided(4, 4).unwrap().get_spans(&docs).unwrap();
        assert_eq!(
            bounds(&r2),
            vec![vec![(0, 1)], vec![(0, 4)], vec![(0, 4), (4, 6)]]
        );

        // (window=4, stride=2) -> [[0..1], [0..4], [0..4, 2..6]]
        let r3 = SpanGetter::strided(4, 2).unwrap().get_spans(&docs).unwrap();
        assert_eq!(
            bounds(&r3),
            vec![vec![(0, 1)], vec![(0, 4)], vec![(0, 4), (2, 6)]]
        );

        // Empty doc returns empty span list
        let empty = vec![Doc::new(Arc::new(Vocab::new()))];
        assert!(
            SpanGetter::strided(4, 2)
                .unwrap()
                .get_spans(&empty)
                .unwrap()[0]
                .is_empty()
        );
        assert!(SpanGetter::DocSpans.get_spans(&empty).unwrap()[0].is_empty());
        assert!(SpanGetter::SentSpans.get_spans(&empty).unwrap()[0].is_empty());
    }

    #[test]
    fn sent_spans_e030_invalid_strided_and_custom_serialization_rejected() {
        let doc = make_doc(&["Hello", "world", "."]);
        let err = SpanGetter::SentSpans
            .get_spans(std::slice::from_ref(&doc))
            .unwrap_err();
        assert_eq!(err.code(), Some("E030"));

        assert!(SpanGetter::strided(0, 1).is_err());
        assert!(SpanGetter::strided(4, 0).is_err());
        assert!(SpanGetter::strided(4, 5).is_err());

        let custom = SpanGetter::custom(|docs| Ok(get_doc_spans(docs)));
        assert!(!custom.is_serializable());
        assert!(matches!(
            custom.to_bytes(),
            Err(SpacyError::Serialization { .. })
        ));

        let bytes = SpanGetter::strided(128, 96).unwrap().to_bytes().unwrap();
        let reloaded = SpanGetter::from_bytes(&bytes, None).unwrap();
        assert!(matches!(
            reloaded,
            SpanGetter::StridedSpans {
                window: 128,
                stride: 96
            }
        ));
    }
}
