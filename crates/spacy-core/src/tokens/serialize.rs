//! Pure-Rust attribute arrays (`AttrArray`), `Doc` serialization helpers, and the
//! zlib-compressed MessagePack `.spacy` container (`DocBin`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads, zlib_compress, zlib_decompress_with_limit};
use spacy_tensor::array::Floats2d;
use spacy_tensor::msgpack_numpy::{dumps_floats2d, loads_floats2d};

use crate::attrs::AttrId;
use crate::parts_of_speech::Pos;
use crate::structs::{
    SENT_START_FALSE, SENT_START_TRUE, SENT_START_UNSET, TokenData, validate_ent_iob,
};
use crate::symbols;
use crate::tokens::doc::Doc;
use crate::tokens::span_group::SpanGroup;
use crate::tokens::underscore::{ExtValue, UserDataKey};
use crate::typedefs::HashId;
use crate::util::{BytesGetter, BytesSetter, ensure_path, from_bytes_map, to_bytes_map};
use crate::vocab::Vocab;

// DD:DQ-54 — Implement pure-Rust AttrArray and Doc exclude-filtered serialization.
// DD:DQ-55 — Implement zlib-compressed MessagePack DocBin container using spacy_infra::serde helpers.
// DD:DQ-121 — Roundtrip Doc::tensor in Doc and DocBin via spacy_tensor::msgpack_numpy with strict shape validation.
// DD:DQ-350 — Enforce 512 MiB DocBin zlib decompression limit, checked token/cell arithmetic, and document-array length consistency.
// DD:O-4 — Release O-4 tensor serialization guards in Doc and DocBin.

/// Container format version string matching Python spaCy's `DocBin` (`"0.1"`).
pub const DOCBIN_VERSION: &str = "0.1";

/// Maximum decompressed MessagePack payload size accepted by [`DocBin::from_bytes`] and
/// [`DocBin::from_disk`] (512 MiB).
pub const MAX_DOCBIN_DECOMPRESSED_BYTES: usize = 512 * 1024 * 1024;

/// Default 13 token attributes serialized by [`DocBin`] (matching `spacy/tokens/_serialize.py`).
pub const DEFAULT_DOCBIN_ATTRS: [AttrId; 13] = [
    AttrId::Orth,
    AttrId::Norm,
    AttrId::Tag,
    AttrId::Head,
    AttrId::Dep,
    AttrId::EntIob,
    AttrId::EntType,
    AttrId::EntKbId,
    AttrId::EntId,
    AttrId::Lemma,
    AttrId::Morph,
    AttrId::Pos,
    AttrId::SentStart,
];

/// Binary newtype ensuring `Vec<u8>` serializes as MessagePack `bin` rather than an integer array.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct MsgpackBytes(pub(crate) Vec<u8>);

impl Serialize for MsgpackBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

struct MsgpackBytesVisitor;

impl<'de> Visitor<'de> for MsgpackBytesVisitor {
    type Value = MsgpackBytes;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("binary byte buffer")
    }

    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
        Ok(MsgpackBytes(v.to_vec()))
    }

    fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> std::result::Result<Self::Value, E> {
        Ok(MsgpackBytes(v))
    }

    fn visit_seq<A: de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
        while let Some(b) = seq.next_element::<u8>()? {
            out.push(b);
        }
        Ok(MsgpackBytes(out))
    }
}

impl<'de> Deserialize<'de> for MsgpackBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_bytes(MsgpackBytesVisitor)
    }
}

/// Pure safe Rust 2D row-major `u64` matrix backing `Doc::to_array` and `Doc::from_array`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttrArray {
    nrows: usize,
    ncols: usize,
    data: Vec<u64>,
}

impl AttrArray {
    /// Construct a validated `nrows x ncols` [`AttrArray`] from row-major `data`.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `nrows * ncols != data.len()`.
    pub fn new(nrows: usize, ncols: usize, data: Vec<u64>) -> Result<Self> {
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            SpacyError::InvalidInput(String::from("AttrArray dimensions overflow usize"))
        })?;
        if data.len() != expected {
            return Err(SpacyError::InvalidInput(format!(
                "AttrArray data length ({}) does not match {nrows} x {ncols} ({expected})",
                data.len()
            )));
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Return the number of token rows.
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Return the number of attribute columns.
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Return `true` if the array has zero rows or zero columns.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.nrows == 0 || self.ncols == 0
    }

    /// Return the `u64` value at `(row, col)`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<u64> {
        if row < self.nrows && col < self.ncols {
            self.data.get(row * self.ncols + col).copied()
        } else {
            None
        }
    }

    /// Return a slice covering row `row`, or `None` if `row >= nrows`.
    #[must_use]
    pub fn row(&self, row: usize) -> Option<&[u64]> {
        if row < self.nrows {
            let start = row * self.ncols;
            Some(&self.data[start..start + self.ncols])
        } else {
            None
        }
    }

    /// Return the entire contiguous row-major `u64` slice.
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.data
    }

    /// Consume the array and return its underlying `Vec<u64>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<u64> {
        self.data
    }
}

/// Read a single `AttrId` value from `TokenData` in spaCy's `u64` array encoding.
///
/// Negative `HEAD` and `SENT_START` (`-1`) values use two's-complement `u64` bit encoding.
pub(crate) fn read_token_attr(td: &TokenData, attr: AttrId) -> Result<u64> {
    if attr.flag_bit().is_some() {
        return Ok(u64::from(td.lex.check_flag(attr)));
    }
    let val = match attr {
        AttrId::Id => td.lex.id,
        AttrId::Orth => td.lex.orth,
        AttrId::Lower => td.lex.lower,
        AttrId::Norm => {
            if td.norm != 0 {
                td.norm
            } else {
                td.lex.norm
            }
        }
        AttrId::Shape => td.lex.shape,
        AttrId::Prefix => td.lex.prefix,
        AttrId::Suffix => td.lex.suffix,
        AttrId::Length => td.lex.length,
        AttrId::Lang => td.lex.lang,
        AttrId::Tag => td.tag,
        AttrId::Pos => td.pos.as_u64(),
        AttrId::Morph => td.morph,
        AttrId::Lemma => td.lemma,
        AttrId::Dep => td.dep,
        AttrId::Head => (td.head as i64) as u64,
        AttrId::SentStart => (td.sent_start as i64) as u64,
        AttrId::Spacy => u64::from(td.spacy),
        AttrId::EntIob => u64::from(td.ent_iob),
        AttrId::EntType => td.ent_type,
        AttrId::EntId => td.ent_id,
        AttrId::EntKbId => td.ent_kb_id,
        AttrId::Idx => td.idx as u64,
        _ => {
            return Err(SpacyError::InvalidInput(format!(
                "attribute '{}' ({}) is not supported in Doc::to_array",
                attr.as_str(),
                attr.as_u64()
            )));
        }
    };
    Ok(val)
}

/// Validate that `attr` is writable via `Doc::from_array` (or an immutable column skipped during load).
fn validate_from_array_attr(attr: AttrId) -> Result<()> {
    match attr {
        AttrId::Orth
        | AttrId::Spacy
        | AttrId::Norm
        | AttrId::Tag
        | AttrId::Pos
        | AttrId::Morph
        | AttrId::Lemma
        | AttrId::Dep
        | AttrId::Head
        | AttrId::SentStart
        | AttrId::EntIob
        | AttrId::EntType
        | AttrId::EntId
        | AttrId::EntKbId => Ok(()),
        _ => Err(SpacyError::InvalidInput(format!(
            "attribute '{}' ({}) is not supported in Doc::from_array",
            attr.as_str(),
            attr.as_u64()
        ))),
    }
}

/// Build an [`AttrArray`] for `doc` over the requested `attrs`.
pub(crate) fn doc_to_array(doc: &Doc, attrs: &[AttrId]) -> Result<AttrArray> {
    let tokens = doc.tokens_slice();
    let nrows = tokens.len();
    let ncols = attrs.len();
    let mut data = Vec::with_capacity(nrows * ncols);
    for td in tokens {
        for &attr in attrs {
            data.push(read_token_attr(td, attr)?);
        }
    }
    AttrArray::new(nrows, ncols, data)
}

/// Build a single-column `Vec<u64>` for `doc` and `attr`.
pub(crate) fn doc_to_array_single(doc: &Doc, attr: AttrId) -> Result<Vec<u64>> {
    let tokens = doc.tokens_slice();
    let mut data = Vec::with_capacity(tokens.len());
    for td in tokens {
        data.push(read_token_attr(td, attr)?);
    }
    Ok(data)
}

/// Load attributes from `array` into `doc` with atomic pre-validation.
pub(crate) fn doc_from_array(doc: &mut Doc, attrs: &[AttrId], array: &AttrArray) -> Result<()> {
    let len = doc.len();
    if array.nrows() != len || array.ncols() != attrs.len() {
        return Err(SpacyError::domain(
            "E045",
            format!(
                "Attribute array shape ({}, {}) does not match Doc length ({len}) and attrs length ({}).",
                array.nrows(),
                array.ncols(),
                attrs.len()
            ),
        ));
    }

    for &attr in attrs {
        validate_from_array_attr(attr)?;
    }

    // Pre-validate every column value before mutating any token.
    for row_idx in 0..len {
        let row = array
            .row(row_idx)
            .ok_or_else(|| SpacyError::Internal(String::from("AttrArray row out of bounds")))?;
        for (col_idx, &attr) in attrs.iter().enumerate() {
            let v = row[col_idx];
            match attr {
                AttrId::Pos if Pos::from_u64(v).is_none() => {
                    return Err(SpacyError::InvalidInput(format!(
                        "invalid universal POS id {v} at row {row_idx}"
                    )));
                }
                AttrId::EntIob => {
                    let b = u8::try_from(v).map_err(|_| {
                        SpacyError::domain("E982", format!("Invalid entity IOB value '{v}'."))
                    })?;
                    validate_ent_iob(b)?;
                }
                AttrId::Head => {
                    let rel = v as i64;
                    let target = row_idx as i64 + rel;
                    if target < 0 || target >= len as i64 {
                        return Err(SpacyError::domain(
                            "E026",
                            format!(
                                "Token head offset {rel} at index {row_idx} points out of bounds ({target}) for Doc of length {len}."
                            ),
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    // Ensure every non-empty MORPH hash is registered in Vocab::morphology before mutation.
    if let Some(morph_col) = attrs.iter().position(|&a| a == AttrId::Morph) {
        let vocab = Arc::clone(doc.vocab());
        for row_idx in 0..len {
            let row = array
                .row(row_idx)
                .ok_or_else(|| SpacyError::Internal(String::from("AttrArray row out of bounds")))?;
            let v = row[morph_col];
            if v != 0 && v != symbols::UNDERSCORE && !vocab.morphology().contains_id(v)? {
                let morph_str = vocab.strings().get(v)?;
                vocab.morphology().add(&morph_str)?;
            }
        }
    }

    let mut has_head = false;
    let mut has_nonzero_dep = false;
    let has_dep_col = attrs.contains(&AttrId::Dep);

    let tokens = doc.tokens_slice_mut();
    for (row_idx, td) in tokens.iter_mut().enumerate() {
        let row = array
            .row(row_idx)
            .ok_or_else(|| SpacyError::Internal(String::from("AttrArray row out of bounds")))?;
        for (col_idx, &attr) in attrs.iter().enumerate() {
            let v = row[col_idx];
            match attr {
                AttrId::Orth | AttrId::Spacy => {}
                AttrId::Norm => {
                    td.norm = if v == td.lex.norm { 0 } else { v };
                }
                AttrId::Tag => td.tag = v,
                AttrId::Pos => {
                    // INVARIANT: Every Pos value was validated via Pos::from_u64 in the pre-check loop.
                    td.pos = Pos::from_u64(v).expect("validated Pos id");
                }
                AttrId::Morph => td.morph = v,
                AttrId::Lemma => td.lemma = v,
                AttrId::Dep => {
                    td.dep = v;
                    if v != 0 {
                        has_nonzero_dep = true;
                    }
                }
                AttrId::Head => {
                    has_head = true;
                    td.head = (v as i64) as i32;
                }
                AttrId::SentStart => {
                    let s = v as i64;
                    td.sent_start = if s > 0 {
                        SENT_START_TRUE
                    } else if s < 0 {
                        SENT_START_FALSE
                    } else {
                        SENT_START_UNSET
                    };
                }
                AttrId::EntIob => td.ent_iob = v as u8,
                AttrId::EntType => td.ent_type = v,
                AttrId::EntId => td.ent_id = v,
                AttrId::EntKbId => td.ent_kb_id = v,
                _ => {}
            }
        }
    }

    doc.recompute_tree_caches();
    if has_head && has_dep_col && has_nonzero_dep {
        doc.set_sent_starts_from_heads();
    }
    Ok(())
}

/// Collect all non-empty strings referenced by `doc` for self-contained serialization.
fn collect_doc_strings(doc: &Doc, out: &mut BTreeSet<String>) -> Result<()> {
    let strings = doc.vocab().strings();
    let mut record_id = |id: HashId| -> Result<()> {
        if id != 0 && symbols::name_from_id(id).is_none() {
            let s = strings.get(id)?;
            out.insert(s.to_string());
        }
        Ok(())
    };

    for td in doc.tokens_slice() {
        record_id(td.lex.orth)?;
        record_id(td.norm)?;
        record_id(td.tag)?;
        record_id(td.dep)?;
        record_id(td.lemma)?;
        record_id(td.morph)?;
        record_id(td.ent_type)?;
        record_id(td.ent_id)?;
        record_id(td.ent_kb_id)?;
    }
    for group in doc.spans().values() {
        for rec in group.records() {
            record_id(rec.label)?;
            record_id(rec.kb_id)?;
            record_id(rec.id)?;
        }
    }
    Ok(())
}

fn encode_u64_le(values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_u64_le(bytes: &[u8]) -> Result<Vec<u64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(SpacyError::Serialization {
            format: "msgpack",
            message: format!(
                "binary u64 buffer length {} is not a multiple of 8",
                bytes.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        // INVARIANT: chunks_exact(8) yields slices of length exactly 8.
        let arr: [u8; 8] = chunk.try_into().expect("8-byte chunk");
        out.push(u64::from_le_bytes(arr));
    }
    Ok(out)
}

fn encode_i32_le(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn decode_i32_le(bytes: &[u8]) -> Result<Vec<i32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(SpacyError::Serialization {
            format: "msgpack",
            message: format!(
                "binary i32 buffer length {} is not a multiple of 4",
                bytes.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        // INVARIANT: chunks_exact(4) yields slices of length exactly 4.
        let arr: [u8; 4] = chunk.try_into().expect("4-byte chunk");
        out.push(i32::from_le_bytes(arr));
    }
    Ok(out)
}

fn serialize_span_groups_map(spans: &BTreeMap<String, SpanGroup>) -> Result<Vec<u8>> {
    let mut encoded: BTreeMap<String, MsgpackBytes> = BTreeMap::new();
    for (key, group) in spans {
        encoded.insert(key.clone(), MsgpackBytes(group.to_bytes()?));
    }
    msgpack_dumps(&encoded)
}

fn deserialize_span_groups_map(bytes: &[u8]) -> Result<BTreeMap<String, SpanGroup>> {
    if bytes.is_empty() {
        return Ok(BTreeMap::new());
    }
    let encoded: BTreeMap<String, MsgpackBytes> = msgpack_loads(bytes)?;
    let mut out = BTreeMap::new();
    for (key, raw) in encoded {
        out.insert(key, SpanGroup::from_bytes_new(&raw.0)?);
    }
    Ok(out)
}

fn serialize_user_data(user_data: &BTreeMap<UserDataKey, ExtValue>) -> Result<Vec<u8>> {
    let entries: Vec<(&UserDataKey, &ExtValue)> = user_data.iter().collect();
    msgpack_dumps(&entries)
}

fn deserialize_user_data(bytes: &[u8]) -> Result<BTreeMap<UserDataKey, ExtValue>> {
    if bytes.is_empty() {
        return Ok(BTreeMap::new());
    }
    let entries: Vec<(UserDataKey, ExtValue)> = msgpack_loads(bytes)?;
    Ok(entries.into_iter().collect())
}

/// Normalize a `DocBin` attribute list: deduplicate, remove `SPACY`, sort ascending,
/// and place `ORTH` at index `0`.
fn normalize_docbin_attrs(attrs: &[AttrId]) -> Result<Vec<AttrId>> {
    let mut set: BTreeSet<AttrId> = BTreeSet::new();
    for &attr in attrs {
        if attr == AttrId::Spacy {
            continue;
        }
        validate_from_array_attr(attr)?;
        set.insert(attr);
    }
    set.remove(&AttrId::Orth);
    let mut out = Vec::with_capacity(set.len() + 1);
    out.push(AttrId::Orth);
    out.extend(set);
    Ok(out)
}

/// Serialize a single [`Doc`] into an `exclude`-filtered MessagePack bundle.
pub(crate) fn doc_to_bytes(doc: &Doc, exclude: &[&str]) -> Result<Vec<u8>> {
    let attrs = normalize_docbin_attrs(&DEFAULT_DOCBIN_ATTRS)?;
    let attr_ids: Vec<u64> = attrs.iter().map(|a| a.as_u64()).collect();
    let arr = doc_to_array(doc, &attrs)?;
    let array_body_bytes = encode_u64_le(arr.as_slice());
    let spaces_bytes: Vec<u8> = doc
        .tokens_slice()
        .iter()
        .map(|td| u8::from(td.spacy))
        .collect();
    let mut flags_map = BTreeMap::new();
    flags_map.insert(String::from("has_unknown_spaces"), doc.has_unknown_spaces());

    let mut string_set = BTreeSet::new();
    collect_doc_strings(doc, &mut string_set)?;
    let strings_vec: Vec<String> = string_set.into_iter().collect();

    let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
    getters.insert("array_head", Box::new(move || msgpack_dumps(&attr_ids)));
    getters.insert("array_body", Box::new(move || Ok(array_body_bytes.clone())));
    getters.insert("spaces", Box::new(move || Ok(spaces_bytes.clone())));
    getters.insert("flags", Box::new(move || msgpack_dumps(&flags_map)));
    getters.insert("strings", Box::new(move || msgpack_dumps(&strings_vec)));
    getters.insert("cats", Box::new(|| msgpack_dumps(doc.cats())));
    getters.insert("spans", Box::new(|| serialize_span_groups_map(doc.spans())));
    getters.insert(
        "user_data",
        Box::new(|| serialize_user_data(doc.user_data())),
    );
    getters.insert(
        "tensor",
        Box::new(|| {
            if doc.tensor().is_empty() {
                Ok(Vec::new())
            } else {
                dumps_floats2d(doc.tensor())
            }
        }),
    );

    to_bytes_map(&getters, exclude)
}

/// Deserialize an `exclude`-filtered MessagePack bundle into an empty [`Doc`].
///
/// Returns `E033` if `doc` is not empty and rejects non-2D or row-mismatched tensor payloads.
pub(crate) fn doc_from_bytes(doc: &mut Doc, bytes: &[u8], exclude: &[&str]) -> Result<()> {
    if !doc.is_empty() {
        return Err(SpacyError::domain(
            "E033",
            "Cannot load into a non-empty Doc. Create a new empty Doc first.",
        ));
    }

    let mut loaded_attrs: Option<Vec<AttrId>> = None;
    let mut loaded_body: Option<Vec<u64>> = None;
    let mut loaded_spaces: Option<Vec<bool>> = None;
    let mut loaded_flags: BTreeMap<String, bool> = BTreeMap::new();
    let mut loaded_strings: Vec<String> = Vec::new();
    let mut loaded_cats: BTreeMap<String, f64> = BTreeMap::new();
    let mut loaded_spans: BTreeMap<String, SpanGroup> = BTreeMap::new();
    let mut loaded_user_data: BTreeMap<UserDataKey, ExtValue> = BTreeMap::new();
    let mut loaded_tensor: Option<Floats2d> = None;

    {
        let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
        setters.insert(
            "tensor",
            Box::new(|payload| {
                if !payload.is_empty() {
                    loaded_tensor = Some(loads_floats2d(payload)?);
                }
                Ok(())
            }),
        );
        setters.insert(
            "strings",
            Box::new(|payload| {
                if !payload.is_empty() {
                    loaded_strings = msgpack_loads(payload)?;
                }
                Ok(())
            }),
        );
        setters.insert(
            "array_head",
            Box::new(|payload| {
                let raw: Vec<u64> = msgpack_loads(payload)?;
                let mut attrs = Vec::with_capacity(raw.len());
                for id in raw {
                    let attr = AttrId::from_u64(id).ok_or_else(|| {
                        SpacyError::InvalidInput(format!("unknown AttrId {id} in Doc payload"))
                    })?;
                    attrs.push(attr);
                }
                loaded_attrs = Some(attrs);
                Ok(())
            }),
        );
        setters.insert(
            "array_body",
            Box::new(|payload| {
                loaded_body = Some(decode_u64_le(payload)?);
                Ok(())
            }),
        );
        setters.insert(
            "spaces",
            Box::new(|payload| {
                loaded_spaces = Some(payload.iter().map(|&b| b != 0).collect());
                Ok(())
            }),
        );
        setters.insert(
            "flags",
            Box::new(|payload| {
                if !payload.is_empty() {
                    loaded_flags = msgpack_loads(payload)?;
                }
                Ok(())
            }),
        );
        setters.insert(
            "cats",
            Box::new(|payload| {
                if !payload.is_empty() {
                    loaded_cats = msgpack_loads(payload)?;
                }
                Ok(())
            }),
        );
        setters.insert(
            "spans",
            Box::new(|payload| {
                loaded_spans = deserialize_span_groups_map(payload)?;
                Ok(())
            }),
        );
        setters.insert(
            "user_data",
            Box::new(|payload| {
                loaded_user_data = deserialize_user_data(payload)?;
                Ok(())
            }),
        );

        from_bytes_map(bytes, &mut setters, exclude)?;
    }

    let vocab = Arc::clone(doc.vocab());
    for s in &loaded_strings {
        vocab.strings().add(s)?;
    }

    let has_unknown_spaces = loaded_flags
        .get("has_unknown_spaces")
        .copied()
        .unwrap_or(false);

    let mut rebuilt = if let (Some(attrs), Some(body), Some(spaces)) =
        (loaded_attrs, loaded_body, loaded_spaces)
    {
        let ncols = attrs.len();
        let nrows = spaces.len();
        let arr = AttrArray::new(nrows, ncols, body)?;
        let orth_col = attrs
            .iter()
            .position(|&a| a == AttrId::Orth)
            .ok_or_else(|| SpacyError::Serialization {
                format: "msgpack",
                message: String::from("Doc payload missing required ORTH attribute column"),
            })?;
        let mut words: Vec<Arc<str>> = Vec::with_capacity(nrows);
        for row_idx in 0..nrows {
            let orth_id = arr.get(row_idx, orth_col).ok_or_else(|| {
                SpacyError::Internal(String::from("AttrArray index out of bounds"))
            })?;
            words.push(vocab.strings().get(orth_id)?);
        }
        let spaces_opt = if has_unknown_spaces {
            None
        } else {
            Some(spaces.as_slice())
        };
        let mut d = Doc::from_words(Arc::clone(&vocab), &words, spaces_opt)?;
        doc_from_array(&mut d, &attrs, &arr)?;
        d
    } else {
        Doc::new(Arc::clone(&vocab))
    };

    *rebuilt.cats_mut() = loaded_cats;
    for (k, group) in loaded_spans {
        rebuilt.set_span_group(k, group)?;
    }
    *rebuilt.user_data_mut() = loaded_user_data;
    if let Some(tensor) = loaded_tensor {
        rebuilt.set_tensor(tensor)?;
    }

    *doc = rebuilt;
    Ok(())
}

/// Persist a single [`Doc`] directly to a file path.
pub(crate) fn doc_to_disk(doc: &Doc, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
    let target = ensure_path(path);
    let bytes = doc_to_bytes(doc, exclude)?;
    fs::write(target, bytes)?;
    Ok(())
}

/// Load a single [`Doc`] directly from a file path into an empty [`Doc`].
pub(crate) fn doc_from_disk(doc: &mut Doc, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
    if !doc.is_empty() {
        return Err(SpacyError::domain(
            "E033",
            "Cannot load into a non-empty Doc. Create a new empty Doc first.",
        ));
    }
    let target = ensure_path(path);
    let bytes = fs::read(target)?;
    doc_from_bytes(doc, &bytes, exclude)
}

#[derive(Serialize, Deserialize)]
struct DocBinWire {
    version: String,
    attrs: Vec<u64>,
    tokens: MsgpackBytes,
    spaces: MsgpackBytes,
    lengths: MsgpackBytes,
    strings: Vec<String>,
    cats: Vec<BTreeMap<String, f64>>,
    flags: Vec<BTreeMap<String, bool>>,
    span_groups: Vec<MsgpackBytes>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    user_data: Option<Vec<MsgpackBytes>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tensor: Option<Vec<MsgpackBytes>>,
}

/// Compressed binary container for storing and transferring collections of [`Doc`]s.
///
/// Corresponds to Python `spacy.tokens.DocBin`.
///
/// Produces `.spacy` wire-compatible MessagePack envelopes compressed with zlib,
/// pure little-endian `u64`/`i32` binary arrays, a deterministic sorted string
/// table, and strict merge compatibility checks (`E166`).
///
/// # Differences from Upstream
///
/// Enforces an explicit decompressed size cap ([`MAX_DOCBIN_DECOMPRESSED_BYTES`],
/// 512 MiB by default) and integer overflow checks when loading untrusted bytes.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_core::{Doc, DocBin, Vocab};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Arc::new(Vocab::new());
/// let doc = Doc::from_words(Arc::clone(&vocab), &["Hello", "world"], Some(&[true, false]))?;
/// let mut bin = DocBin::new();
/// bin.add(&doc)?;
/// let bytes = bin.to_bytes()?;
/// let restored = DocBin::from_bytes(&bytes)?.get_docs(vocab)?;
/// assert_eq!(restored.len(), 1);
/// assert_eq!(restored[0].text(), "Hello world");
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DocBin {
    attrs: Vec<AttrId>,
    store_user_data: bool,
    tokens: Vec<u64>,
    spaces: Vec<u8>,
    lengths: Vec<i32>,
    strings: BTreeSet<String>,
    cats: Vec<BTreeMap<String, f64>>,
    flags: Vec<BTreeMap<String, bool>>,
    span_groups: Vec<Vec<u8>>,
    user_data: Vec<Vec<u8>>,
    tensors: Vec<Floats2d>,
}

impl Default for DocBin {
    fn default() -> Self {
        Self::new()
    }
}

impl DocBin {
    /// Create an empty `DocBin` with spaCy's default 13 attributes and `store_user_data = false`.
    #[must_use]
    pub fn new() -> Self {
        // INVARIANT: DEFAULT_DOCBIN_ATTRS contains only supported compile-time AttrId constants.
        let attrs =
            normalize_docbin_attrs(&DEFAULT_DOCBIN_ATTRS).expect("DEFAULT_DOCBIN_ATTRS are valid");
        Self {
            attrs,
            store_user_data: false,
            tokens: Vec::new(),
            spaces: Vec::new(),
            lengths: Vec::new(),
            strings: BTreeSet::new(),
            cats: Vec::new(),
            flags: Vec::new(),
            span_groups: Vec::new(),
            user_data: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Create an empty `DocBin` with custom `attrs` and `store_user_data` settings.
    ///
    /// `SPACY` is omitted (spaces are stored separately), remaining attributes are sorted
    /// ascending, and `ORTH` is placed at index `0`.
    pub fn with_options(attrs: &[AttrId], store_user_data: bool) -> Result<Self> {
        let normalized = normalize_docbin_attrs(attrs)?;
        Ok(Self {
            attrs: normalized,
            store_user_data,
            tokens: Vec::new(),
            spaces: Vec::new(),
            lengths: Vec::new(),
            strings: BTreeSet::new(),
            cats: Vec::new(),
            flags: Vec::new(),
            span_groups: Vec::new(),
            user_data: Vec::new(),
            tensors: Vec::new(),
        })
    }

    /// Return the normalized attribute columns stored in this `DocBin`.
    #[must_use]
    pub fn attrs(&self) -> &[AttrId] {
        &self.attrs
    }

    /// Return whether `Doc::user_data` is serialized for added documents.
    #[must_use]
    pub const fn store_user_data(&self) -> bool {
        self.store_user_data
    }

    /// Return the number of documents stored in this `DocBin`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Return `true` if no documents are stored in this `DocBin`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// Append a [`Doc`] to this `DocBin`.
    pub fn add(&mut self, doc: &Doc) -> Result<()> {
        let doc_len = i32::try_from(doc.len()).map_err(|_| {
            SpacyError::InvalidInput(format!("Doc length {} exceeds i32::MAX", doc.len()))
        })?;
        let arr = doc_to_array(doc, &self.attrs)?;
        let span_bytes = serialize_span_groups_map(doc.spans())?;
        let ud_bytes = if self.store_user_data {
            Some(serialize_user_data(doc.user_data())?)
        } else {
            None
        };

        let mut new_strings = BTreeSet::new();
        collect_doc_strings(doc, &mut new_strings)?;

        // Commit into self only after every fallible step succeeds.
        self.tokens.extend_from_slice(arr.as_slice());
        self.spaces
            .extend(doc.tokens_slice().iter().map(|td| u8::from(td.spacy)));
        self.lengths.push(doc_len);
        self.strings.extend(new_strings);
        self.cats.push(doc.cats().clone());
        let mut flags = BTreeMap::new();
        flags.insert(String::from("has_unknown_spaces"), doc.has_unknown_spaces());
        self.flags.push(flags);
        self.span_groups.push(span_bytes);
        if let Some(ud) = ud_bytes {
            self.user_data.push(ud);
        }
        self.tensors.push(doc.tensor().clone());
        Ok(())
    }

    /// Reconstruct all stored documents using the provided shared [`Vocab`].
    pub fn get_docs(&self, vocab: Arc<Vocab>) -> Result<Vec<Doc>> {
        for s in &self.strings {
            vocab.strings().add(s)?;
        }

        let ncols = self.attrs.len();
        let mut docs = Vec::with_capacity(self.lengths.len());
        let mut tok_offset = 0usize;

        for (doc_idx, &len_i32) in self.lengths.iter().enumerate() {
            let doc_len = usize::try_from(len_i32).map_err(|_| SpacyError::Serialization {
                format: "msgpack",
                message: format!("negative document length {len_i32} in DocBin"),
            })?;
            let end_tok =
                tok_offset
                    .checked_add(doc_len)
                    .ok_or_else(|| SpacyError::Serialization {
                        format: "msgpack",
                        message: String::from("DocBin token offset overflows usize"),
                    })?;
            let start_cell =
                tok_offset
                    .checked_mul(ncols)
                    .ok_or_else(|| SpacyError::Serialization {
                        format: "msgpack",
                        message: String::from("DocBin token cell offset overflows usize"),
                    })?;
            let end_cell = end_tok
                .checked_mul(ncols)
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("DocBin token cell end offset overflows usize"),
                })?;
            if end_tok > self.spaces.len() || end_cell > self.tokens.len() {
                return Err(SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("DocBin token/space buffer truncated"),
                });
            }

            let slice_u64 = &self.tokens[start_cell..end_cell];
            let sub_arr = AttrArray::new(doc_len, ncols, slice_u64.to_vec())?;

            let mut words: Vec<Arc<str>> = Vec::with_capacity(doc_len);
            for row_idx in 0..doc_len {
                // INVARIANT: ORTH is always placed at column index 0 by normalize_docbin_attrs.
                let orth_id = sub_arr.get(row_idx, 0).ok_or_else(|| {
                    SpacyError::Internal(String::from("DocBin ORTH out of bounds"))
                })?;
                words.push(vocab.strings().get(orth_id)?);
            }

            let has_unknown_spaces = self
                .flags
                .get(doc_idx)
                .and_then(|f| f.get("has_unknown_spaces"))
                .copied()
                .unwrap_or(false);

            let mut doc = if has_unknown_spaces {
                Doc::from_words(Arc::clone(&vocab), &words, None)?
            } else {
                let doc_spaces: Vec<bool> = self.spaces[tok_offset..end_tok]
                    .iter()
                    .map(|&b| b != 0)
                    .collect();
                Doc::from_words(Arc::clone(&vocab), &words, Some(&doc_spaces))?
            };

            doc_from_array(&mut doc, &self.attrs, &sub_arr)?;

            if let Some(cats) = self.cats.get(doc_idx) {
                *doc.cats_mut() = cats.clone();
            }
            if let Some(span_bytes) = self.span_groups.get(doc_idx) {
                let span_map = deserialize_span_groups_map(span_bytes)?;
                for (key, group) in span_map {
                    doc.set_span_group(key, group)?;
                }
            }
            if self.store_user_data
                && let Some(ud_bytes) = self.user_data.get(doc_idx)
            {
                *doc.user_data_mut() = deserialize_user_data(ud_bytes)?;
            }
            if let Some(tensor) = self.tensors.get(doc_idx)
                && !tensor.is_empty()
            {
                doc.set_tensor(tensor.clone())?;
            }

            docs.push(doc);
            tok_offset = end_tok;
        }

        Ok(docs)
    }

    /// Merge all documents from `other` into `self`.
    ///
    /// Returns [`SpacyError::Domain`] (`E166`) if `attrs` or `store_user_data` differ.
    pub fn merge(&mut self, other: &DocBin) -> Result<()> {
        if self.attrs != other.attrs {
            return Err(SpacyError::domain(
                "E166",
                "Cannot merge DocBin objects with different attribute lists.",
            ));
        }
        if self.store_user_data != other.store_user_data {
            return Err(SpacyError::domain(
                "E166",
                "Cannot merge DocBin objects with different store_user_data settings.",
            ));
        }
        self.tokens.extend_from_slice(&other.tokens);
        self.spaces.extend_from_slice(&other.spaces);
        self.lengths.extend_from_slice(&other.lengths);
        self.strings.extend(other.strings.iter().cloned());
        self.cats.extend(other.cats.iter().cloned());
        self.flags.extend(other.flags.iter().cloned());
        self.span_groups.extend(other.span_groups.iter().cloned());
        if self.store_user_data {
            self.user_data.extend(other.user_data.iter().cloned());
        }
        self.tensors.extend(other.tensors.iter().cloned());
        Ok(())
    }

    /// Serialize this `DocBin` to deterministic zlib-compressed MessagePack bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let tensor_field = if self.tensors.iter().all(Floats2d::is_empty) {
            None
        } else {
            let mut encoded = Vec::with_capacity(self.tensors.len());
            for t in &self.tensors {
                if t.is_empty() {
                    encoded.push(MsgpackBytes(Vec::new()));
                } else {
                    encoded.push(MsgpackBytes(dumps_floats2d(t)?));
                }
            }
            Some(encoded)
        };

        let wire = DocBinWire {
            version: String::from(DOCBIN_VERSION),
            attrs: self.attrs.iter().map(|a| a.as_u64()).collect(),
            tokens: MsgpackBytes(encode_u64_le(&self.tokens)),
            spaces: MsgpackBytes(self.spaces.clone()),
            lengths: MsgpackBytes(encode_i32_le(&self.lengths)),
            strings: self.strings.iter().cloned().collect(),
            cats: self.cats.clone(),
            flags: self.flags.clone(),
            span_groups: self.span_groups.iter().cloned().map(MsgpackBytes).collect(),
            user_data: if self.store_user_data {
                Some(self.user_data.iter().cloned().map(MsgpackBytes).collect())
            } else {
                None
            },
            tensor: tensor_field,
        };
        let raw_msgpack = msgpack_dumps(&wire)?;
        zlib_compress(&raw_msgpack)
    }

    /// Deserialize a `DocBin` from zlib-compressed MessagePack bytes using the default
    /// [`MAX_DOCBIN_DECOMPRESSED_BYTES`] (512 MiB) decompression cap.
    ///
    /// Returns [`SpacyError::Domain`] (`E1014`) on corrupt or oversized zlib input and rejects
    /// malformed, non-2D, array-mismatched, or row-mismatched payloads explicitly.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_limit(bytes, MAX_DOCBIN_DECOMPRESSED_BYTES)
    }

    /// Deserialize a `DocBin` from zlib-compressed MessagePack bytes with an explicit
    /// `max_decompressed_bytes` cap.
    pub fn from_bytes_with_limit(bytes: &[u8], max_decompressed_bytes: usize) -> Result<Self> {
        let raw_msgpack =
            zlib_decompress_with_limit(bytes, max_decompressed_bytes).map_err(|err| {
                SpacyError::domain(
                    "E1014",
                    format!("Failed to decompress DocBin zlib payload: {err}"),
                )
            })?;
        let wire: DocBinWire = msgpack_loads(&raw_msgpack)?;

        let mut attrs = Vec::with_capacity(wire.attrs.len());
        for id in wire.attrs {
            let attr = AttrId::from_u64(id).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown AttrId {id} in DocBin"))
            })?;
            validate_from_array_attr(attr)?;
            attrs.push(attr);
        }
        if attrs.first().copied() != Some(AttrId::Orth) {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("DocBin attrs must place ORTH at index 0"),
            });
        }

        let tokens = decode_u64_le(&wire.tokens.0)?;
        let spaces = wire.spaces.0;
        let lengths = decode_i32_le(&wire.lengths.0)?;
        let doc_count = lengths.len();

        let mut total_tokens = 0usize;
        for &l in &lengths {
            let ul = usize::try_from(l).map_err(|_| SpacyError::Serialization {
                format: "msgpack",
                message: format!("negative document length {l} in DocBin"),
            })?;
            total_tokens =
                total_tokens
                    .checked_add(ul)
                    .ok_or_else(|| SpacyError::Serialization {
                        format: "msgpack",
                        message: String::from("DocBin total token count overflows usize"),
                    })?;
        }
        let expected_token_cells =
            total_tokens
                .checked_mul(attrs.len())
                .ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("DocBin token attribute matrix size overflows usize"),
                })?;
        if spaces.len() != total_tokens || tokens.len() != expected_token_cells {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("DocBin lengths do not match tokens/spaces payload size"),
            });
        }

        if !wire.cats.is_empty() && wire.cats.len() != doc_count {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "DocBin cats list length {} does not match document count {doc_count}",
                    wire.cats.len()
                ),
            });
        }
        if !wire.flags.is_empty() && wire.flags.len() != doc_count {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "DocBin flags list length {} does not match document count {doc_count}",
                    wire.flags.len()
                ),
            });
        }
        if !wire.span_groups.is_empty() && wire.span_groups.len() != doc_count {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "DocBin span_groups list length {} does not match document count {doc_count}",
                    wire.span_groups.len()
                ),
            });
        }
        if let Some(ref ud_list) = wire.user_data
            && ud_list.len() != doc_count
        {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "DocBin user_data list length {} does not match document count {doc_count}",
                    ud_list.len()
                ),
            });
        }

        let tensors = match wire.tensor {
            None => vec![Floats2d::empty(); doc_count],
            Some(raw_list) => {
                if raw_list.len() != doc_count {
                    return Err(SpacyError::Tensor(format!(
                        "DocBin tensor list length {} does not match document count {doc_count}",
                        raw_list.len()
                    )));
                }
                let mut decoded = Vec::with_capacity(raw_list.len());
                for (doc_idx, item) in raw_list.into_iter().enumerate() {
                    if item.0.is_empty() {
                        decoded.push(Floats2d::empty());
                    } else {
                        let mat = loads_floats2d(&item.0)?;
                        let expected_rows = lengths[doc_idx] as usize;
                        if !mat.is_empty() && mat.nrows() != expected_rows {
                            return Err(SpacyError::Tensor(format!(
                                "DocBin doc #{doc_idx} tensor row count {} does not match doc length {expected_rows}",
                                mat.nrows()
                            )));
                        }
                        decoded.push(mat);
                    }
                }
                decoded
            }
        };

        let store_user_data = wire.user_data.is_some();
        let user_data = match wire.user_data {
            Some(list) => list.into_iter().map(|b| b.0).collect(),
            None => Vec::new(),
        };

        Ok(Self {
            attrs,
            store_user_data,
            tokens,
            spaces,
            lengths,
            strings: wire.strings.into_iter().collect(),
            cats: wire.cats,
            flags: wire.flags,
            span_groups: wire.span_groups.into_iter().map(|b| b.0).collect(),
            user_data,
            tensors,
        })
    }

    /// Write this `DocBin` directly to disk (typically with a `.spacy` extension).
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let target = ensure_path(path);
        let bytes = self.to_bytes()?;
        fs::write(target, bytes)?;
        Ok(())
    }

    /// Load a `DocBin` directly from disk.
    pub fn from_disk(path: impl AsRef<Path>) -> Result<Self> {
        let target = ensure_path(path);
        let bytes = fs::read(target)?;
        Self::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::tokens::doc::SetEntsDefault;
    use crate::tokens::span_group::SpanRecord;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(label: &str, ext: &str) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "spacy_core_serialize_{label}_{}_{seq}.{ext}",
            std::process::id()
        ))
    }

    fn build_annotated_doc(vocab: &Arc<Vocab>) -> Doc {
        let mut doc = Doc::from_words(
            Arc::clone(vocab),
            &["Apple", "bought", "a", "startup", "."],
            Some(&[true, true, true, false, false]),
        )
        .unwrap();

        doc.token_mut(0).unwrap().set_pos(Pos::Propn);
        doc.token_mut(0).unwrap().set_tag_str("NNP").unwrap();
        doc.token_mut(0).unwrap().set_lemma_str("Apple").unwrap();
        doc.token_mut(0).unwrap().set_dep_str("nsubj").unwrap();
        doc.token_mut(0)
            .unwrap()
            .set_morph_str("Number=Sing")
            .unwrap();

        doc.token_mut(1).unwrap().set_pos(Pos::Verb);
        doc.token_mut(1).unwrap().set_tag_str("VBD").unwrap();
        doc.token_mut(1).unwrap().set_lemma_str("buy").unwrap();
        doc.token_mut(1).unwrap().set_dep_str("ROOT").unwrap();
        doc.token_mut(1)
            .unwrap()
            .set_morph_str("Tense=Past|VerbForm=Fin")
            .unwrap();

        doc.token_mut(3).unwrap().set_pos(Pos::Noun);
        doc.token_mut(3).unwrap().set_dep_str("dobj").unwrap();
        doc.token_mut(4).unwrap().set_pos(Pos::Punct);
        doc.token_mut(4).unwrap().set_dep_str("punct").unwrap();

        doc.set_head(0, 1).unwrap();
        doc.set_head(1, 1).unwrap();
        doc.set_head(2, 3).unwrap();
        doc.set_head(3, 1).unwrap();
        doc.set_head(4, 1).unwrap();
        doc.set_sent_starts_from_heads();

        let org = vocab.strings().add("ORG").unwrap();
        doc.set_ents(
            &[SpanRecord::with_label(0, 1, org)],
            SetEntsDefault::Outside,
        )
        .unwrap();
        doc.cats_mut().insert(String::from("FINANCE"), 0.92);

        let mut sg = SpanGroup::with_spans("chunks", vec![SpanRecord::new(2, 4)]);
        sg.attrs_mut()
            .insert(String::from("kind"), ExtValue::String(String::from("NP")));
        doc.set_span_group("chunks", sg).unwrap();

        doc.user_data_mut().insert(
            UserDataKey::doc_ext("trace"),
            ExtValue::Bytes(vec![0xde, 0xad, 0xbe, 0xef]),
        );
        doc.user_data_mut()
            .insert(UserDataKey::Custom(String::from("ver")), ExtValue::Int(3));
        doc
    }

    #[test]
    fn attr_array_signed_encoding_validation_and_roundtrip() {
        let vocab = Arc::new(Vocab::new());
        let src = build_annotated_doc(&vocab);

        let attrs = [
            AttrId::Pos,
            AttrId::Tag,
            AttrId::Lemma,
            AttrId::Morph,
            AttrId::Dep,
            AttrId::Head,
            AttrId::SentStart,
            AttrId::EntIob,
            AttrId::EntType,
        ];
        let arr = src.to_array(&attrs).unwrap();
        assert_eq!((arr.nrows(), arr.ncols()), (5, attrs.len()));

        // Negative relative head on token 3 (head=1 => rel = -2) uses two's complement u64.
        let heads = src.to_array_single(AttrId::Head).unwrap();
        assert_eq!(heads[3], (-2_i64) as u64);
        let sent_starts = src.to_array_single(AttrId::SentStart).unwrap();
        assert_eq!(sent_starts[0], 1_u64);
        assert_eq!(sent_starts[1], (-1_i64) as u64);

        let mut dst = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "bought", "a", "startup", "."],
            Some(&[true, true, true, false, false]),
        )
        .unwrap();
        dst.from_array(&attrs, &arr).unwrap();
        assert_eq!(dst.get(0).unwrap().pos(), Pos::Propn);
        assert_eq!(dst.get(1).unwrap().lemma_().unwrap().as_ref(), "buy");
        assert_eq!(dst.get(3).unwrap().head().i(), 1);
        assert_eq!(
            dst.get(1).unwrap().morph().unwrap().to_string(),
            "Tense=Past|VerbForm=Fin"
        );
        assert!(dst.is_sentenced());
        assert_eq!(dst.ents().len(), 1);

        // Dimension mismatch returns E045.
        let wrong = AttrArray::new(1, 1, vec![0]).unwrap();
        assert_eq!(
            dst.from_array(&attrs, &wrong).unwrap_err().code(),
            Some("E045")
        );

        // Invalid ENT_IOB returns E982.
        let bad_iob = AttrArray::new(5, 1, vec![0, 0, 9, 0, 0]).unwrap();
        assert_eq!(
            dst.from_array(&[AttrId::EntIob], &bad_iob)
                .unwrap_err()
                .code(),
            Some("E982")
        );
    }

    #[test]
    fn doc_bytes_disk_exclude_e033_and_o4_tensor_guard() {
        let vocab_src = Arc::new(Vocab::new());
        let doc = build_annotated_doc(&vocab_src);

        let bytes = doc.to_bytes(&[]).unwrap();
        assert_eq!(bytes, doc.to_bytes(&[]).unwrap());

        // Non-empty target Doc returns E033.
        let mut non_empty = Doc::from_words(Arc::clone(&vocab_src), &["x"], None).unwrap();
        assert_eq!(
            non_empty.from_bytes(&bytes, &[]).unwrap_err().code(),
            Some("E033")
        );

        // Roundtrip into fresh Vocab works seamlessly.
        let vocab_dst = Arc::new(Vocab::new());
        let mut loaded = Doc::new(Arc::clone(&vocab_dst));
        loaded.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(loaded.text(), doc.text());
        assert_eq!(loaded.get(1).unwrap().lemma_().unwrap().as_ref(), "buy");
        assert_eq!(loaded.ents()[0].text(), "Apple");
        assert_eq!(loaded.cats(), doc.cats());
        assert_eq!(loaded.spans(), doc.spans());
        assert_eq!(loaded.user_data(), doc.user_data());

        // Exclude user_data and spans.
        let excluded_bytes = doc.to_bytes(&["user_data", "spans"]).unwrap();
        let mut partial = Doc::new(Arc::clone(&vocab_dst));
        partial.from_bytes(&excluded_bytes, &[]).unwrap();
        assert!(partial.user_data().is_empty());
        assert!(partial.spans().is_empty());

        // Disk roundtrip.
        let path = temp_path("doc_single", "bin");
        doc.to_disk(&path, &[]).unwrap();
        let mut from_file = Doc::new(Arc::clone(&vocab_dst));
        from_file.from_disk(&path, &[]).unwrap();
        assert_eq!(from_file.text(), doc.text());
        let _ = fs::remove_file(&path);

        // Non-empty Doc::tensor roundtrips cleanly via msgpack_numpy; corrupt / row-mismatched tensors fail.
        let mut doc_with_tensor = build_annotated_doc(&vocab_src);
        let t = Floats2d::from_vec(
            5,
            2,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        )
        .unwrap();
        doc_with_tensor.set_tensor(t.clone()).unwrap();
        let t_bytes = doc_with_tensor.to_bytes(&[]).unwrap();
        let mut t_loaded = Doc::new(Arc::clone(&vocab_dst));
        t_loaded.from_bytes(&t_bytes, &[]).unwrap();
        assert_eq!(t_loaded.tensor(), &t);

        // Corrupt tensor payload returns explicit Serialization/Tensor error.
        let mut raw_bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(&bytes).unwrap();
        raw_bundle.insert(String::from("tensor"), vec![1, 2, 3, 4]);
        let with_corrupt_tensor = msgpack_dumps(&raw_bundle).unwrap();
        let mut target = Doc::new(Arc::clone(&vocab_dst));
        assert!(target.from_bytes(&with_corrupt_tensor, &[]).is_err());

        // Row-mismatched tensor payload returns explicit Tensor error.
        let wrong_rows = dumps_floats2d(&Floats2d::zeros(2, 2).unwrap()).unwrap();
        raw_bundle.insert(String::from("tensor"), wrong_rows);
        let with_wrong_rows = msgpack_dumps(&raw_bundle).unwrap();
        let mut target2 = Doc::new(Arc::clone(&vocab_dst));
        assert!(matches!(
            target2.from_bytes(&with_wrong_rows, &[]),
            Err(SpacyError::Tensor(_))
        ));
    }

    #[test]
    fn docbin_roundtrip_merge_determinism_and_error_guards() {
        let vocab_src = Arc::new(Vocab::new());
        let doc1 = build_annotated_doc(&vocab_src);
        let doc2 = Doc::from_words(Arc::clone(&vocab_src), &["한국어", "테스트"], None).unwrap();

        let mut bin1 = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
        assert_eq!(bin1.attrs()[0], AttrId::Orth);
        bin1.add(&doc1).unwrap();

        let mut bin2 = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
        bin2.add(&doc2).unwrap();

        // Merge mismatch checks (E166).
        let bin_no_ud = DocBin::new();
        assert_eq!(bin1.merge(&bin_no_ud).unwrap_err().code(), Some("E166"));
        let bin_custom_attrs = DocBin::with_options(&[AttrId::Orth, AttrId::Pos], true).unwrap();
        assert_eq!(
            bin1.merge(&bin_custom_attrs).unwrap_err().code(),
            Some("E166")
        );

        // Valid merge.
        bin1.merge(&bin2).unwrap();
        assert_eq!(bin1.len(), 2);

        // Deterministic bytes & disk roundtrip.
        let bytes_a = bin1.to_bytes().unwrap();
        let bytes_b = bin1.to_bytes().unwrap();
        assert_eq!(bytes_a, bytes_b);

        let path = temp_path("corpus", "spacy");
        bin1.to_disk(&path).unwrap();
        let loaded_bin = DocBin::from_disk(&path).unwrap();
        let _ = fs::remove_file(&path);

        let vocab_dst = Arc::new(Vocab::new());
        let docs = loaded_bin.get_docs(Arc::clone(&vocab_dst)).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].text(), doc1.text());
        assert_eq!(docs[0].ents()[0].text(), "Apple");
        assert_eq!(docs[0].cats(), doc1.cats());
        assert_eq!(docs[0].spans(), doc1.spans());
        assert_eq!(docs[0].user_data(), doc1.user_data());
        assert_eq!(
            docs[0].get(1).unwrap().morph().unwrap().to_string(),
            "Tense=Past|VerbForm=Fin"
        );
        assert_eq!(docs[1].text(), "한국어 테스트 ");
        assert!(docs[1].has_unknown_spaces());

        // store_user_data = false omits user_data.
        let mut no_ud_bin = DocBin::new();
        no_ud_bin.add(&doc1).unwrap();
        let no_ud_docs = DocBin::from_bytes(&no_ud_bin.to_bytes().unwrap())
            .unwrap()
            .get_docs(Arc::clone(&vocab_dst))
            .unwrap();
        assert!(no_ud_docs[0].user_data().is_empty());

        // Corrupt zlib bytes -> E1014.
        assert_eq!(
            DocBin::from_bytes(b"corrupt-zlib").unwrap_err().code(),
            Some("E1014")
        );

        // When all docs have empty tensors, wire.tensor is omitted (None) for Python DocBin parity.
        let raw_mp_empty =
            zlib_decompress_with_limit(&bytes_a, MAX_DOCBIN_DECOMPRESSED_BYTES).unwrap();
        let wire_empty: DocBinWire = msgpack_loads(&raw_mp_empty).unwrap();
        assert!(wire_empty.tensor.is_none());

        // Non-empty Doc::tensor roundtrips cleanly through DocBin; mismatched rows fail explicitly.
        let mut doc_with_t = build_annotated_doc(&vocab_src);
        let expected_t = Floats2d::from_vec(
            5,
            2,
            vec![0.5, -0.5, 1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.5, 3.5],
        )
        .unwrap();
        doc_with_t.set_tensor(expected_t.clone()).unwrap();
        let mut t_bin = DocBin::new();
        t_bin.add(&doc_with_t).unwrap();
        t_bin.add(&doc2).unwrap();
        let t_bin_bytes = t_bin.to_bytes().unwrap();
        let t_docs = DocBin::from_bytes(&t_bin_bytes)
            .unwrap()
            .get_docs(Arc::clone(&vocab_dst))
            .unwrap();
        assert_eq!(t_docs[0].tensor(), &expected_t);
        assert!(t_docs[1].tensor().is_empty());

        // Row-mismatched or corrupt tensor inside DocBin -> explicit error.
        let mut wire_bad: DocBinWire = msgpack_loads(&raw_mp_empty).unwrap();
        wire_bad.tensor = Some(vec![
            MsgpackBytes(dumps_floats2d(&Floats2d::zeros(1, 2).unwrap()).unwrap()),
            MsgpackBytes(Vec::new()),
        ]);
        let compressed_bad = zlib_compress(&msgpack_dumps(&wire_bad).unwrap()).unwrap();
        assert!(matches!(
            DocBin::from_bytes(&compressed_bad),
            Err(SpacyError::Tensor(_))
        ));
    }

    #[test]
    fn docbin_enforces_decompression_cap_and_array_consistency() {
        assert_eq!(MAX_DOCBIN_DECOMPRESSED_BYTES, 512 * 1024 * 1024);

        let vocab = Arc::new(Vocab::new());
        let doc1 = build_annotated_doc(&vocab);
        let doc2 = Doc::from_words(Arc::clone(&vocab), &["Hi"], Some(&[false])).unwrap();
        let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
        bin.add(&doc1).unwrap();
        bin.add(&doc2).unwrap();
        let bytes = bin.to_bytes().unwrap();

        // 1. Decompression limit exceeded -> E1014.
        let err = DocBin::from_bytes_with_limit(&bytes, 16).unwrap_err();
        assert_eq!(err.code(), Some("E1014"));

        let raw_mp = zlib_decompress_with_limit(&bytes, MAX_DOCBIN_DECOMPRESSED_BYTES).unwrap();

        // 2. Mismatched cats length (1 != 2) -> Serialization error.
        let mut bad_cats: DocBinWire = msgpack_loads(&raw_mp).unwrap();
        bad_cats.cats.pop();
        let comp_cats = zlib_compress(&msgpack_dumps(&bad_cats).unwrap()).unwrap();
        assert!(matches!(
            DocBin::from_bytes(&comp_cats),
            Err(SpacyError::Serialization {
                format: "msgpack",
                ..
            })
        ));

        // 3. Mismatched flags length (1 != 2) -> Serialization error.
        let mut bad_flags: DocBinWire = msgpack_loads(&raw_mp).unwrap();
        bad_flags.flags.pop();
        let comp_flags = zlib_compress(&msgpack_dumps(&bad_flags).unwrap()).unwrap();
        assert!(matches!(
            DocBin::from_bytes(&comp_flags),
            Err(SpacyError::Serialization {
                format: "msgpack",
                ..
            })
        ));

        // 4. Mismatched span_groups length (1 != 2) -> Serialization error.
        let mut bad_spans: DocBinWire = msgpack_loads(&raw_mp).unwrap();
        bad_spans.span_groups.pop();
        let comp_spans = zlib_compress(&msgpack_dumps(&bad_spans).unwrap()).unwrap();
        assert!(matches!(
            DocBin::from_bytes(&comp_spans),
            Err(SpacyError::Serialization {
                format: "msgpack",
                ..
            })
        ));

        // 5. Mismatched user_data length when Some (1 != 2) -> Serialization error.
        let mut bad_ud: DocBinWire = msgpack_loads(&raw_mp).unwrap();
        bad_ud.user_data.as_mut().unwrap().pop();
        let comp_ud = zlib_compress(&msgpack_dumps(&bad_ud).unwrap()).unwrap();
        assert!(matches!(
            DocBin::from_bytes(&comp_ud),
            Err(SpacyError::Serialization {
                format: "msgpack",
                ..
            })
        ));

        // 6. Empty cats/flags/span_groups permitted for minimal legacy compatibility.
        let mut minimal: DocBinWire = msgpack_loads(&raw_mp).unwrap();
        minimal.cats.clear();
        minimal.flags.clear();
        minimal.span_groups.clear();
        minimal.user_data = None;
        let comp_min = zlib_compress(&msgpack_dumps(&minimal).unwrap()).unwrap();
        let loaded = DocBin::from_bytes(&comp_min).unwrap();
        assert_eq!(loaded.len(), 2);
    }
}
