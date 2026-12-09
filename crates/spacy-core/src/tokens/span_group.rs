//! Index-record based span collections (`SpanRecord`, `SpanGroup`) without back-references to `Doc`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::tokens::doc::Doc;
use crate::tokens::span::Span;
use crate::tokens::underscore::ExtValue;
use crate::typedefs::HashId;

// DD:DQ-47 — Store SpanGroup as self-reference-free SpanRecord slices with registration bounds validation.
// DD:DQ-50 — Store SpanGroup::attrs deterministically in BTreeMap<String, ExtValue>.

/// Fixed-size copyable token-index record describing a span inside a [`SpanGroup`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpanRecord {
    /// Inclusive start token index.
    pub start: usize,
    /// Exclusive end token index.
    pub end: usize,
    /// Optional span label hash (`0` = unset).
    pub label: HashId,
    /// Optional knowledge-base ID hash (`0` = unset).
    pub kb_id: HashId,
    /// Optional span identifier hash (`0` = unset).
    pub id: HashId,
}

impl SpanRecord {
    /// Create a plain [`SpanRecord`] covering token range `[start, end)` with unset metadata.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end,
            label: 0,
            kb_id: 0,
            id: 0,
        }
    }

    /// Create a [`SpanRecord`] with an explicit label hash.
    #[must_use]
    pub const fn with_label(start: usize, end: usize, label: HashId) -> Self {
        Self {
            start,
            end,
            label,
            kb_id: 0,
            id: 0,
        }
    }

    /// Create a [`SpanRecord`] copying boundaries and metadata from a [`Span`].
    #[must_use]
    pub const fn from_span(span: Span<'_>) -> Self {
        Self {
            start: span.start(),
            end: span.end(),
            label: span.label(),
            kb_id: span.kb_id(),
            id: span.id(),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SpanGroupWire {
    name: String,
    attrs: BTreeMap<String, ExtValue>,
    spans: Vec<SpanRecord>,
}

/// Named collection of potentially overlapping or duplicate [`SpanRecord`] entries.
///
/// Unlike Python spaCy's `SpanGroup`, this container avoids holding a back-reference
/// to `Doc` so `Doc::spans` owns `SpanGroup`s safely without `unsafe` code or reference
/// cycles.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanGroup {
    name: String,
    spans: Vec<SpanRecord>,
    attrs: BTreeMap<String, ExtValue>,
}

impl SpanGroup {
    /// Create an empty `SpanGroup` with the given `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            spans: Vec::new(),
            attrs: BTreeMap::new(),
        }
    }

    /// Create a `SpanGroup` pre-populated with `spans`.
    #[must_use]
    pub fn with_spans(name: impl Into<String>, spans: Vec<SpanRecord>) -> Self {
        Self {
            name: name.into(),
            spans,
            attrs: BTreeMap::new(),
        }
    }

    /// Return the name of this span group.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Update the name of this span group.
    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    /// Return the number of spans in this group.
    #[must_use]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Return `true` if this group contains no spans.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Return a slice of all underlying [`SpanRecord`] entries.
    #[must_use]
    pub fn records(&self) -> &[SpanRecord] {
        &self.spans
    }

    /// Return a mutable reference to the underlying [`SpanRecord`] vector.
    #[must_use]
    pub fn records_mut(&mut self) -> &mut Vec<SpanRecord> {
        &mut self.spans
    }

    /// Append a [`SpanRecord`] to this group.
    pub fn push(&mut self, record: SpanRecord) {
        self.spans.push(record);
    }

    /// Append multiple [`SpanRecord`] entries to this group.
    pub fn extend<I: IntoIterator<Item = SpanRecord>>(&mut self, iter: I) {
        self.spans.extend(iter);
    }

    /// Remove all span records from this group.
    pub fn clear(&mut self) {
        self.spans.clear();
    }

    /// Return `true` if any two spans in this group overlap.
    ///
    /// Adjacent spans such as `[0, 2)` and `[2, 4)` are not considered overlapping.
    #[must_use]
    pub fn has_overlap(&self) -> bool {
        if self.spans.len() < 2 {
            return false;
        }
        let mut ranges: Vec<(usize, usize)> = self.spans.iter().map(|r| (r.start, r.end)).collect();
        ranges.sort_unstable();
        let mut last_end = ranges[0].1;
        for &(start, end) in &ranges[1..] {
            if start < last_end {
                return true;
            }
            if end > last_end {
                last_end = end;
            }
        }
        false
    }

    /// Return a shared reference to the group's deterministic metadata attributes.
    #[must_use]
    pub fn attrs(&self) -> &BTreeMap<String, ExtValue> {
        &self.attrs
    }

    /// Return a mutable reference to the group's deterministic metadata attributes.
    #[must_use]
    pub fn attrs_mut(&mut self) -> &mut BTreeMap<String, ExtValue> {
        &mut self.attrs
    }

    /// Validate that every [`SpanRecord`] lies within `0..=doc_len` with `start <= end`.
    pub fn validate_bounds(&self, doc_len: usize) -> Result<()> {
        for (idx, rec) in self.spans.iter().enumerate() {
            if rec.start > rec.end || rec.end > doc_len {
                return Err(SpacyError::domain(
                    "E035",
                    format!(
                        "Error creating span in SpanGroup '{}' at index {idx} with start {} and end {} for Doc of length {doc_len}.",
                        self.name, rec.start, rec.end
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Materialize all span records as [`Span`] views bound to `doc`.
    ///
    /// Returns [`SpacyError::Domain`] (`E035`) if any record exceeds `doc.len()`.
    pub fn iter_on<'a>(&'a self, doc: &'a Doc) -> Result<Vec<Span<'a>>> {
        self.validate_bounds(doc.len())?;
        Ok(self
            .spans
            .iter()
            .map(|rec| Span::with_metadata(doc, rec.start, rec.end, rec.label, rec.kb_id, rec.id))
            .collect())
    }

    /// Materialize the span record at `idx` as a [`Span`] view bound to `doc`.
    ///
    /// Returns `Ok(None)` if `idx >= self.len()`, or [`SpacyError::Domain`] (`E035`)
    /// if the record's boundaries are invalid for `doc`.
    pub fn get_on<'a>(&self, doc: &'a Doc, idx: usize) -> Result<Option<Span<'a>>> {
        let Some(rec) = self.spans.get(idx) else {
            return Ok(None);
        };
        if rec.start > rec.end || rec.end > doc.len() {
            return Err(SpacyError::domain(
                "E035",
                format!(
                    "Error creating span in SpanGroup '{}' at index {idx} with start {} and end {} for Doc of length {}.",
                    self.name,
                    rec.start,
                    rec.end,
                    doc.len()
                ),
            ));
        }
        Ok(Some(Span::with_metadata(
            doc, rec.start, rec.end, rec.label, rec.kb_id, rec.id,
        )))
    }

    /// Serialize this span group (`name`, `attrs`, `spans`) to deterministic MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let wire = SpanGroupWire {
            name: self.name.clone(),
            attrs: self.attrs.clone(),
            spans: self.spans.clone(),
        };
        msgpack_dumps(&wire)
    }

    /// Deserialize MessagePack bytes into this span group, replacing its previous contents atomically.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let wire: SpanGroupWire = msgpack_loads(bytes)?;
        self.name = wire.name;
        self.attrs = wire.attrs;
        self.spans = wire.spans;
        Ok(())
    }

    /// Construct a new [`SpanGroup`] directly from MessagePack bytes.
    pub fn from_bytes_new(bytes: &[u8]) -> Result<Self> {
        let mut group = Self::new("");
        group.from_bytes(bytes)?;
        Ok(group)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::vocab::Vocab;

    #[test]
    fn span_group_overlaps_adjacent_bounds_and_serialization() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["New", "York", "City", "Hall"],
            Some(&[true, true, true, false]),
        )
        .unwrap();

        let loc = vocab.strings().add("LOC").unwrap();

        // Adjacent spans [0, 2) and [2, 4) do NOT overlap.
        let mut adj = SpanGroup::with_spans(
            "sc",
            vec![
                SpanRecord::with_label(0, 2, loc),
                SpanRecord::with_label(2, 4, loc),
            ],
        );
        assert!(!adj.has_overlap());

        // Overlapping + duplicate spans are allowed and detected by has_overlap().
        adj.push(SpanRecord::with_label(1, 3, loc));
        adj.push(SpanRecord::with_label(1, 3, loc));
        assert!(adj.has_overlap());
        assert_eq!(adj.len(), 4);

        adj.attrs_mut()
            .insert(String::from("score"), ExtValue::Float(0.95));

        // Roundtrip MessagePack deterministically.
        let bytes1 = adj.to_bytes().unwrap();
        let bytes2 = adj.to_bytes().unwrap();
        assert_eq!(bytes1, bytes2);
        let decoded = SpanGroup::from_bytes_new(&bytes1).unwrap();
        assert_eq!(decoded, adj);

        // Register on Doc & materialize views.
        doc.set_span_group("sc", adj).unwrap();
        let views = doc.spans_for("sc").unwrap().unwrap();
        assert_eq!(views.len(), 4);
        assert_eq!(views[0].text(), "New York");
        assert_eq!(views[2].text(), "York City");

        // Out-of-bounds SpanGroup rejected on registration with E035.
        let bad = SpanGroup::with_spans("bad", vec![SpanRecord::new(0, 10)]);
        assert_eq!(
            doc.set_span_group("bad", bad).unwrap_err().code(),
            Some("E035")
        );
    }
}
