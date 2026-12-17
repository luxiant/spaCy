//! Single-ownership [`Example`], strongly typed [`ExampleDict`], pseudo-projective
//! dependency projectivization, and aligned gold lookup.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::{AlignmentMode, Doc, SetEntsDefault};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads};
use spacy_ml::parser_internals::nonproj::DELIMITER as NONPROJ_DELIMITER;

use crate::alignment::Alignment;
use crate::diag;
use crate::iob_utils::{
    biluo_tags_to_spans, doc_to_biluo_tags, offsets_to_biluo_tags,
    offsets_to_biluo_tags_with_missing,
};

// DD:DQ-178 — Define single-ownership Example, strongly typed ExampleDict without exposing serde_json::Value, and full get_aligned_* / projectivize / split_sents contracts.
// DD:DQ-3 — Keep serde_json types completely isolated behind crate-owned ExampleDict JSON/ExtValue conversions.

const ENT_IOB_OUTSIDE: u64 = 2;

/// Strongly typed entity annotation representation for [`ExampleDict`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntityAnnotations {
    /// Character-offset entity triples `(start_char, end_char, label)`.
    Offsets(Vec<(usize, usize, String)>),
    /// Per-token BILUO tag sequence (`"-"`, `"O"`, `"B-X"`, `"I-X"`, `"L-X"`, `"U-X"`).
    Tags(Vec<String>),
}

/// Strongly typed training annotation dictionary supporting both flat and nested spaCy v3 layouts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExampleDict {
    /// Optional raw document text used to infer token spaces when `spaces` is omitted.
    pub text: Option<String>,
    /// Token texts (`ORTH` / `words`).
    pub words: Option<Vec<String>>,
    /// Per-token trailing space flags (`SPACY` / `spaces`).
    pub spaces: Option<Vec<bool>>,
    /// Per-token sentence start flags (`SENT_START` / `sent_starts`).
    pub sent_starts: Option<Vec<Option<bool>>>,
    /// Fine-grained POS tags (`TAG` / `tags`).
    pub tags: Option<Vec<String>>,
    /// Coarse Universal Dependencies POS tags (`POS` / `pos`).
    pub pos: Option<Vec<String>>,
    /// Morphological feature strings (`MORPH` / `morphs`).
    pub morphs: Option<Vec<String>>,
    /// Lemmas (`LEMMA` / `lemmas`).
    pub lemmas: Option<Vec<String>>,
    /// Syntactic head token indices (`HEAD` / `heads`).
    pub heads: Option<Vec<Option<usize>>>,
    /// Syntactic dependency labels (`DEP` / `deps`).
    pub deps: Option<Vec<Option<String>>>,
    /// Named entity annotations (`entities` / `ner`).
    pub entities: Option<EntityAnnotations>,
    /// Entity linking annotations keyed by `(start_char, end_char) -> {kb_id: score}`.
    pub links: BTreeMap<(usize, usize), BTreeMap<String, f64>>,
    /// Document-level category annotations (`cats`).
    pub cats: BTreeMap<String, f64>,
    /// Document span groups keyed by group name -> `(start_char, end_char, label, kb_id)`.
    pub spans: BTreeMap<String, Vec<(usize, usize, String, String)>>,
}

/// Internal neutral JSON proxy isolating `serde_json` from the public API.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum JsonProxy {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonProxy>),
    Object(BTreeMap<String, JsonProxy>),
}

impl JsonProxy {
    fn from_ext_value(val: &ExtValue) -> Self {
        match val {
            ExtValue::Null => Self::Null,
            ExtValue::Bool(b) => Self::Bool(*b),
            ExtValue::Int(i) => Self::Int(*i),
            ExtValue::Float(f) => Self::Float(*f),
            ExtValue::String(s) => Self::String(s.clone()),
            ExtValue::Bytes(b) => Self::Array(b.iter().map(|&x| Self::Int(i64::from(x))).collect()),
            ExtValue::Array(items) => Self::Array(items.iter().map(Self::from_ext_value).collect()),
            ExtValue::Map(map) => Self::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), Self::from_ext_value(v)))
                    .collect(),
            ),
        }
    }

    fn into_ext_value(self) -> ExtValue {
        match self {
            Self::Null => ExtValue::Null,
            Self::Bool(b) => ExtValue::Bool(b),
            Self::Int(i) => ExtValue::Int(i),
            Self::Float(f) => ExtValue::Float(f),
            Self::String(s) => ExtValue::String(s),
            Self::Array(items) => {
                ExtValue::Array(items.into_iter().map(Self::into_ext_value).collect())
            }
            Self::Object(map) => ExtValue::Map(
                map.into_iter()
                    .map(|(k, v)| (k, v.into_ext_value()))
                    .collect(),
            ),
        }
    }
}

impl ExampleDict {
    /// Construct an empty [`ExampleDict`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse an [`ExampleDict`] from a UTF-8 JSON object string supporting both nested
    /// (`token_annotation`/`doc_annotation`) and flat spaCy formats.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let proxy: JsonProxy = json_loads(json)?;
        Self::from_json_proxy(&proxy)
    }

    /// Serialize this [`ExampleDict`] to a deterministic nested spaCy v3 JSON string.
    pub fn to_json_str(&self) -> Result<String> {
        let proxy = self.to_json_proxy();
        json_dumps(&proxy)
    }

    /// Convert a crate-owned [`ExtValue::Map`] into an [`ExampleDict`].
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        let proxy = JsonProxy::from_ext_value(value);
        Self::from_json_proxy(&proxy)
    }

    /// Convert this [`ExampleDict`] into a crate-owned [`ExtValue::Map`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        self.to_json_proxy().into_ext_value()
    }

    fn to_json_proxy(&self) -> JsonProxy {
        let mut token_map: BTreeMap<String, JsonProxy> = BTreeMap::new();
        if let Some(words) = &self.words {
            token_map.insert(
                String::from("ORTH"),
                JsonProxy::Array(words.iter().cloned().map(JsonProxy::String).collect()),
            );
        }
        if let Some(spaces) = &self.spaces {
            token_map.insert(
                String::from("SPACY"),
                JsonProxy::Array(spaces.iter().copied().map(JsonProxy::Bool).collect()),
            );
        }
        if let Some(tags) = &self.tags {
            token_map.insert(
                String::from("TAG"),
                JsonProxy::Array(tags.iter().cloned().map(JsonProxy::String).collect()),
            );
        }
        if let Some(lemmas) = &self.lemmas {
            token_map.insert(
                String::from("LEMMA"),
                JsonProxy::Array(lemmas.iter().cloned().map(JsonProxy::String).collect()),
            );
        }
        if let Some(pos) = &self.pos {
            token_map.insert(
                String::from("POS"),
                JsonProxy::Array(pos.iter().cloned().map(JsonProxy::String).collect()),
            );
        }
        if let Some(morphs) = &self.morphs {
            token_map.insert(
                String::from("MORPH"),
                JsonProxy::Array(morphs.iter().cloned().map(JsonProxy::String).collect()),
            );
        }
        if let Some(heads) = &self.heads {
            token_map.insert(
                String::from("HEAD"),
                JsonProxy::Array(
                    heads
                        .iter()
                        .map(|h| match h {
                            Some(v) => JsonProxy::Int(*v as i64),
                            None => JsonProxy::Null,
                        })
                        .collect(),
                ),
            );
        }
        if let Some(deps) = &self.deps {
            token_map.insert(
                String::from("DEP"),
                JsonProxy::Array(
                    deps.iter()
                        .map(|d| match d {
                            Some(s) => JsonProxy::String(s.clone()),
                            None => JsonProxy::Null,
                        })
                        .collect(),
                ),
            );
        }
        if let Some(sent_starts) = &self.sent_starts {
            token_map.insert(
                String::from("SENT_START"),
                JsonProxy::Array(
                    sent_starts
                        .iter()
                        .map(|s| match s {
                            Some(true) => JsonProxy::Int(1),
                            Some(false) => JsonProxy::Int(0),
                            None => JsonProxy::Null,
                        })
                        .collect(),
                ),
            );
        }

        let mut doc_map: BTreeMap<String, JsonProxy> = BTreeMap::new();
        let cats_obj: BTreeMap<String, JsonProxy> = self
            .cats
            .iter()
            .map(|(k, &v)| (k.clone(), JsonProxy::Float(v)))
            .collect();
        doc_map.insert(String::from("cats"), JsonProxy::Object(cats_obj));

        if let Some(entities) = &self.entities {
            let ent_val = match entities {
                EntityAnnotations::Offsets(offsets) => JsonProxy::Array(
                    offsets
                        .iter()
                        .map(|(s, e, l)| {
                            JsonProxy::Array(vec![
                                JsonProxy::Int(*s as i64),
                                JsonProxy::Int(*e as i64),
                                JsonProxy::String(l.clone()),
                            ])
                        })
                        .collect(),
                ),
                EntityAnnotations::Tags(tags) => {
                    JsonProxy::Array(tags.iter().cloned().map(JsonProxy::String).collect())
                }
            };
            doc_map.insert(String::from("entities"), ent_val);
        }

        let mut spans_obj: BTreeMap<String, JsonProxy> = BTreeMap::new();
        for (key, list) in &self.spans {
            let arr = list
                .iter()
                .map(|(s, e, label, kb_id)| {
                    JsonProxy::Array(vec![
                        JsonProxy::Int(*s as i64),
                        JsonProxy::Int(*e as i64),
                        JsonProxy::String(label.clone()),
                        JsonProxy::String(kb_id.clone()),
                    ])
                })
                .collect();
            spans_obj.insert(key.clone(), JsonProxy::Array(arr));
        }
        doc_map.insert(String::from("spans"), JsonProxy::Object(spans_obj));

        let mut links_obj: BTreeMap<String, JsonProxy> = BTreeMap::new();
        for ((start, end), kb_map) in &self.links {
            let inner: BTreeMap<String, JsonProxy> = kb_map
                .iter()
                .map(|(kb, &score)| (kb.clone(), JsonProxy::Float(score)))
                .collect();
            links_obj.insert(format!("{start}:{end}"), JsonProxy::Object(inner));
        }
        doc_map.insert(String::from("links"), JsonProxy::Object(links_obj));

        let mut root = BTreeMap::new();
        root.insert(String::from("doc_annotation"), JsonProxy::Object(doc_map));
        root.insert(
            String::from("token_annotation"),
            JsonProxy::Object(token_map),
        );
        JsonProxy::Object(root)
    }

    fn from_json_proxy(proxy: &JsonProxy) -> Result<Self> {
        let JsonProxy::Object(root) = proxy else {
            return Err(SpacyError::domain(
                "E976",
                "Example dictionary must be a JSON object.",
            ));
        };

        let mut token_raw: BTreeMap<String, &JsonProxy> = BTreeMap::new();
        let mut doc_raw: BTreeMap<String, &JsonProxy> = BTreeMap::new();
        let mut text: Option<String> = None;

        if let Some(ta) = root.get("token_annotation") {
            let JsonProxy::Object(map) = ta else {
                return Err(SpacyError::domain(
                    "E976",
                    "token_annotation must be an object.",
                ));
            };
            for (k, v) in map {
                if !matches!(v, JsonProxy::Null) {
                    token_raw.insert(k.clone(), v);
                }
            }
        }
        if let Some(da) = root.get("doc_annotation") {
            let JsonProxy::Object(map) = da else {
                return Err(SpacyError::domain(
                    "E976",
                    "doc_annotation must be an object.",
                ));
            };
            for (k, v) in map {
                if !matches!(v, JsonProxy::Null) {
                    doc_raw.insert(k.clone(), v);
                }
            }
        }

        for (k, v) in root {
            if matches!(v, JsonProxy::Null) {
                continue;
            }
            match k.as_str() {
                "token_annotation" | "doc_annotation" | "ids" | "brackets" => {}
                "text" | "raw" => {
                    if let JsonProxy::String(s) = v {
                        text = Some(s.clone());
                    }
                }
                "cats" | "links" | "spans" => {
                    doc_raw.insert(k.clone(), v);
                }
                "ner" | "entities" => {
                    doc_raw.insert(String::from("entities"), v);
                }
                _ => {
                    token_raw.insert(k.clone(), v);
                }
            }
        }

        let mut out = Self {
            text,
            ..Self::default()
        };

        for (key, val) in doc_raw {
            match key.as_str() {
                "cats" => {
                    let JsonProxy::Object(map) = val else {
                        return Err(SpacyError::domain(
                            "E974",
                            "doc attribute 'cats' must be a map.",
                        ));
                    };
                    for (cat, score_val) in map {
                        let score = proxy_as_f64(score_val).ok_or_else(|| {
                            SpacyError::domain(
                                "E974",
                                format!("Expected numeric score for cat '{cat}'."),
                            )
                        })?;
                        out.cats.insert(cat.clone(), score);
                    }
                }
                "entities" => {
                    out.entities = Some(parse_entities_proxy(val)?);
                }
                "spans" => {
                    out.spans = parse_spans_proxy(val)?;
                }
                "links" => {
                    out.links = parse_links_proxy(val)?;
                }
                other => {
                    return Err(SpacyError::domain(
                        "E974",
                        format!("Unknown doc attribute: {other}"),
                    ));
                }
            }
        }

        for (raw_key, val) in token_raw {
            if matches!(raw_key.as_str(), "text" | "ids" | "brackets") {
                continue;
            }
            let canonical = canonicalize_token_key(&raw_key).ok_or_else(|| {
                SpacyError::domain(
                    "E983",
                    format!(
                        "Invalid key(s) for 'token_annotation': '{raw_key}'. Available keys: ORTH, SPACY, TAG, POS, LEMMA, DEP, HEAD, SENT_START, MORPH."
                    ),
                )
            })?;
            match canonical {
                "ORTH" => out.words = Some(parse_string_list(val, "ORTH")?),
                "SPACY" => out.spaces = Some(parse_bool_list(val, "SPACY")?),
                "TAG" => out.tags = Some(parse_string_list(val, "TAG")?),
                "POS" => out.pos = Some(parse_string_list(val, "POS")?),
                "LEMMA" => out.lemmas = Some(parse_string_list(val, "LEMMA")?),
                "MORPH" => out.morphs = Some(parse_string_list(val, "MORPH")?),
                "HEAD" => out.heads = Some(parse_opt_usize_list(val, "HEAD")?),
                "DEP" => out.deps = Some(parse_opt_string_list(val, "DEP")?),
                "SENT_START" => out.sent_starts = Some(parse_sent_starts_list(val)?),
                _ => {
                    return Err(SpacyError::domain(
                        "E974",
                        format!("Unknown token attribute: {raw_key}"),
                    ));
                }
            }
        }

        Ok(out)
    }
}

fn canonicalize_token_key(key: &str) -> Option<&'static str> {
    match key {
        "ORTH" | "words" => Some("ORTH"),
        "SPACY" | "spaces" => Some("SPACY"),
        "TAG" | "tags" => Some("TAG"),
        "POS" | "pos" => Some("POS"),
        "LEMMA" | "lemmas" => Some("LEMMA"),
        "DEP" | "deps" => Some("DEP"),
        "HEAD" | "heads" => Some("HEAD"),
        "SENT_START" | "sent_starts" => Some("SENT_START"),
        "MORPH" | "morphs" => Some("MORPH"),
        _ => match key.to_ascii_lowercase().as_str() {
            "words" => Some("ORTH"),
            "spaces" => Some("SPACY"),
            "tags" => Some("TAG"),
            "pos" => Some("POS"),
            "lemmas" => Some("LEMMA"),
            "deps" => Some("DEP"),
            "heads" => Some("HEAD"),
            "sent_starts" => Some("SENT_START"),
            "morphs" => Some("MORPH"),
            _ => None,
        },
    }
}

fn proxy_as_f64(val: &JsonProxy) -> Option<f64> {
    match val {
        JsonProxy::Float(f) if f.is_finite() => Some(*f),
        JsonProxy::Int(i) => Some(*i as f64),
        JsonProxy::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn proxy_as_usize(val: &JsonProxy) -> Option<usize> {
    match val {
        JsonProxy::Int(i) if *i >= 0 => usize::try_from(*i).ok(),
        _ => None,
    }
}

fn parse_string_list(val: &JsonProxy, field: &str) -> Result<Vec<String>> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain(
            "E969",
            format!("Expected string values for field '{field}'."),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            JsonProxy::String(s) => out.push(s.clone()),
            _ => {
                return Err(SpacyError::domain(
                    "E969",
                    format!("Expected string values for field '{field}'."),
                ));
            }
        }
    }
    Ok(out)
}

fn parse_opt_string_list(val: &JsonProxy, field: &str) -> Result<Vec<Option<String>>> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain(
            "E969",
            format!("Expected optional string values for field '{field}'."),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            JsonProxy::Null => out.push(None),
            JsonProxy::String(s) => out.push(Some(s.clone())),
            _ => {
                return Err(SpacyError::domain(
                    "E969",
                    format!("Expected string or null values for field '{field}'."),
                ));
            }
        }
    }
    Ok(out)
}

fn parse_bool_list(val: &JsonProxy, field: &str) -> Result<Vec<bool>> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain(
            "E969",
            format!("Expected boolean values for field '{field}'."),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            JsonProxy::Bool(b) => out.push(*b),
            JsonProxy::Int(0) => out.push(false),
            JsonProxy::Int(1) => out.push(true),
            JsonProxy::String(s) => out.push(!s.is_empty()),
            _ => {
                return Err(SpacyError::domain(
                    "E969",
                    format!("Expected boolean values for field '{field}'."),
                ));
            }
        }
    }
    Ok(out)
}

fn parse_opt_usize_list(val: &JsonProxy, field: &str) -> Result<Vec<Option<usize>>> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain(
            "E969",
            format!("Expected integer values for field '{field}'."),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            JsonProxy::Null => out.push(None),
            other => {
                let u = proxy_as_usize(other).ok_or_else(|| {
                    SpacyError::domain(
                        "E969",
                        format!("Expected non-negative integer for field '{field}'."),
                    )
                })?;
                out.push(Some(u));
            }
        }
    }
    Ok(out)
}

fn parse_sent_starts_list(val: &JsonProxy) -> Result<Vec<Option<bool>>> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain(
            "E969",
            "Expected ternary sent_starts list for field 'SENT_START'.",
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            JsonProxy::Null | JsonProxy::Int(0) => out.push(Some(false)),
            JsonProxy::Bool(b) => out.push(Some(*b)),
            JsonProxy::Int(1) => out.push(Some(true)),
            JsonProxy::Int(-1) => out.push(Some(false)),
            _ => {
                return Err(SpacyError::domain(
                    "E969",
                    "Expected bool, int (-1/0/1), or null in 'SENT_START'.",
                ));
            }
        }
    }
    Ok(out)
}

fn parse_entities_proxy(val: &JsonProxy) -> Result<EntityAnnotations> {
    let JsonProxy::Array(items) = val else {
        return Err(SpacyError::domain("E973", "Unexpected type for NER data."));
    };
    if items.is_empty() {
        return Ok(EntityAnnotations::Offsets(Vec::new()));
    }
    match &items[0] {
        JsonProxy::Array(_) => {
            let mut offsets = Vec::with_capacity(items.len());
            for item in items {
                let JsonProxy::Array(tuple) = item else {
                    return Err(SpacyError::domain("E973", "Unexpected type for NER data."));
                };
                if tuple.len() != 3 {
                    return Err(SpacyError::domain(
                        "E973",
                        "Entity offset tuple must have 3 elements (start, end, label).",
                    ));
                }
                let start = proxy_as_usize(&tuple[0])
                    .ok_or_else(|| SpacyError::domain("E973", "Invalid entity start offset."))?;
                let end = proxy_as_usize(&tuple[1])
                    .ok_or_else(|| SpacyError::domain("E973", "Invalid entity end offset."))?;
                let JsonProxy::String(label) = &tuple[2] else {
                    return Err(SpacyError::domain("E973", "Invalid entity label."));
                };
                offsets.push((start, end, label.clone()));
            }
            Ok(EntityAnnotations::Offsets(offsets))
        }
        JsonProxy::String(_) | JsonProxy::Null => {
            let mut tags = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    JsonProxy::String(s) => tags.push(s.clone()),
                    JsonProxy::Null => tags.push(String::from("-")),
                    _ => {
                        return Err(SpacyError::domain("E973", "Unexpected type for NER data."));
                    }
                }
            }
            Ok(EntityAnnotations::Tags(tags))
        }
        _ => Err(SpacyError::domain("E973", "Unexpected type for NER data.")),
    }
}

type SpanEntryList = Vec<(usize, usize, String, String)>;
/// Aligned dependency `(heads, deps)` pair returned by [`Example::get_aligned_parse`].
pub type AlignedParse = (Vec<Option<usize>>, Vec<Option<String>>);

fn parse_spans_proxy(val: &JsonProxy) -> Result<BTreeMap<String, SpanEntryList>> {
    let JsonProxy::Object(map) = val else {
        return Err(SpacyError::domain(
            "E879",
            "Unexpected type for 'spans' data. Provide a map from keys to span lists.",
        ));
    };
    let mut out = BTreeMap::new();
    for (key, list_val) in map {
        let JsonProxy::Array(list) = list_val else {
            return Err(SpacyError::domain(
                "E879",
                "Unexpected type for 'spans' data. Each key must map to a list of span tuples.",
            ));
        };
        let mut parsed = Vec::with_capacity(list.len());
        for entry in list {
            let JsonProxy::Array(tuple) = entry else {
                return Err(SpacyError::domain(
                    "E879",
                    "Each span entry must be a tuple of at least 2 elements (start_char, end_char).",
                ));
            };
            if tuple.len() < 2 {
                return Err(SpacyError::domain(
                    "E879",
                    "Each span entry must have at least (start_char, end_char).",
                ));
            }
            let start = proxy_as_usize(&tuple[0])
                .ok_or_else(|| SpacyError::domain("E879", "Invalid span start_char."))?;
            let end = proxy_as_usize(&tuple[1])
                .ok_or_else(|| SpacyError::domain("E879", "Invalid span end_char."))?;
            let label = match tuple.get(2) {
                None | Some(JsonProxy::Null) => String::new(),
                Some(JsonProxy::String(s)) => s.clone(),
                _ => {
                    return Err(SpacyError::domain(
                        "E879",
                        "Span label in 'spans' must be a string or null.",
                    ));
                }
            };
            let kb_id = match tuple.get(3) {
                None | Some(JsonProxy::Null) => String::new(),
                Some(JsonProxy::String(s)) => s.clone(),
                _ => {
                    return Err(SpacyError::domain(
                        "E879",
                        "Span kb_id in 'spans' must be a string or null.",
                    ));
                }
            };
            parsed.push((start, end, label, kb_id));
        }
        out.insert(key.clone(), parsed);
    }
    Ok(out)
}

fn parse_links_proxy(val: &JsonProxy) -> Result<BTreeMap<(usize, usize), BTreeMap<String, f64>>> {
    let JsonProxy::Object(map) = val else {
        return Err(SpacyError::domain(
            "E974",
            "Expected object map for doc attribute 'links'.",
        ));
    };
    let mut out = BTreeMap::new();
    for (range_key, inner_val) in map {
        let Some((s_str, e_str)) = range_key
            .split_once(':')
            .or_else(|| range_key.split_once(','))
        else {
            return Err(SpacyError::domain(
                "E981",
                format!("Invalid links offset key '{range_key}'; expected 'start:end'."),
            ));
        };
        let start = s_str.trim().parse::<usize>().map_err(|_| {
            SpacyError::domain(
                "E981",
                format!("Invalid links start offset in '{range_key}'."),
            )
        })?;
        let end = e_str.trim().parse::<usize>().map_err(|_| {
            SpacyError::domain(
                "E981",
                format!("Invalid links end offset in '{range_key}'."),
            )
        })?;
        let JsonProxy::Object(inner) = inner_val else {
            return Err(SpacyError::domain(
                "E980",
                "Each link annotation must map to a dictionary of {kb_id: score}.",
            ));
        };
        let mut kb_scores = BTreeMap::new();
        for (kb, score_val) in inner {
            let score = proxy_as_f64(score_val).ok_or_else(|| {
                SpacyError::domain("E980", format!("Expected numeric score for link '{kb}'."))
            })?;
            kb_scores.insert(kb.clone(), score);
        }
        out.insert((start, end), kb_scores);
    }
    Ok(out)
}

/// Guess trailing spaces when `words` are supplied with raw `text` (`spacy/training/example.pyx::_guess_spaces`).
fn guess_spaces(text: &str, words: &[String]) -> Vec<bool> {
    let text_chars: Vec<char> = text.chars().collect();
    let mut spaces = Vec::with_capacity(words.len());
    let mut pos = 0usize;
    for word in words {
        let word_chars: Vec<char> = word.chars().collect();
        if word_chars.is_empty() {
            spaces.push(false);
            continue;
        }
        let found = text_chars[pos..]
            .windows(word_chars.len())
            .position(|w| w == word_chars.as_slice());
        match found {
            Some(rel) => {
                pos += rel + word_chars.len();
                spaces.push(pos < text_chars.len() && text_chars[pos] == ' ');
            }
            None => spaces.push(true),
        }
    }
    spaces
}

/// Single-ownership training and evaluation pair holding `predicted`, `reference`,
/// and their bidirectional [`Alignment`].
///
/// Corresponds to Python `spacy.training.Example`.
///
/// # Differences from Upstream
///
/// Owns both [`Doc`] instances directly and computes their alignment eagerly on
/// construction so downstream training and scoring are lock-free.
///
/// # Examples
///
/// ```rust
/// use spacy_ml::blank;
/// use spacy_training::Example;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let ex = Example::new(nlp.make_doc("Rust runs")?, nlp.make_doc("Rust runs")?)?;
/// assert_eq!(ex.predicted.len(), 2);
/// assert_eq!(ex.reference.len(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Example {
    /// Predicted (student) [`Doc`].
    pub predicted: Doc,
    /// Reference (gold) [`Doc`].
    pub reference: Doc,
    alignment: Alignment,
}

impl Example {
    /// Construct an [`Example`] with strict token alignment (`E949` if non-whitespace texts differ).
    pub fn new(predicted: Doc, reference: Doc) -> Result<Self> {
        let words_x: Vec<&str> = predicted.iter().map(|t| t.text()).collect();
        let words_y: Vec<&str> = reference.iter().map(|t| t.text()).collect();
        let alignment = Alignment::from_strings_strict(&words_x, &words_y)?;
        Ok(Self {
            predicted,
            reference,
            alignment,
        })
    }

    /// Construct an [`Example`] with an explicit [`Alignment`] (supports diff alignment).
    pub fn from_alignment(predicted: Doc, reference: Doc, alignment: Alignment) -> Result<Self> {
        if alignment.len_x() != predicted.len() || alignment.len_y() != reference.len() {
            return Err(SpacyError::InvalidInput(format!(
                "alignment dimensions ({}, {}) do not match predicted/reference doc lengths ({}, {})",
                alignment.len_x(),
                alignment.len_y(),
                predicted.len(),
                reference.len()
            )));
        }
        Ok(Self {
            predicted,
            reference,
            alignment,
        })
    }

    /// Construct an [`Example`] by building `reference` from a strongly typed [`ExampleDict`].
    pub fn from_dict(predicted: Doc, dict: &ExampleDict) -> Result<Self> {
        let vocab = Arc::clone(predicted.vocab());
        let (words, spaces): (Vec<String>, Option<Vec<bool>>) = match &dict.words {
            Some(w) => {
                let sp = match &dict.spaces {
                    Some(s) => Some(s.clone()),
                    None => dict.text.as_deref().map(|t| guess_spaces(t, w)),
                };
                (w.clone(), sp)
            }
            None => {
                let w: Vec<String> = predicted.iter().map(|t| t.text().to_string()).collect();
                let s: Vec<bool> = predicted
                    .iter()
                    .map(|t| !t.whitespace_().is_empty())
                    .collect();
                (w, Some(s))
            }
        };

        let n_tokens = words.len();
        if let Some(ref sp) = spaces
            && sp.len() != n_tokens
        {
            return Err(SpacyError::domain(
                "E973",
                format!(
                    "spaces length {} does not match words length {n_tokens}.",
                    sp.len()
                ),
            ));
        }

        let mut reference = Doc::from_words(vocab, &words, spaces.as_deref())?;

        // Validate and apply token-level annotations.
        if let Some(ref tags) = dict.tags {
            ensure_len("TAG", tags.len(), n_tokens)?;
            for (i, tag) in tags.iter().enumerate() {
                if !tag.is_empty()
                    && let Some(mut tok) = reference.token_mut(i)
                {
                    tok.set_tag_str(tag)?;
                }
            }
        }
        if let Some(ref pos_list) = dict.pos {
            ensure_len("POS", pos_list.len(), n_tokens)?;
            for (i, p) in pos_list.iter().enumerate() {
                if !p.is_empty() {
                    let parsed = Pos::from_name(p).ok_or_else(|| {
                        SpacyError::domain("E974", format!("Unknown POS tag '{p}'."))
                    })?;
                    if let Some(mut tok) = reference.token_mut(i) {
                        tok.set_pos(parsed);
                    }
                }
            }
        }
        if let Some(ref morphs) = dict.morphs {
            ensure_len("MORPH", morphs.len(), n_tokens)?;
            for (i, m) in morphs.iter().enumerate() {
                if !m.is_empty()
                    && let Some(mut tok) = reference.token_mut(i)
                {
                    tok.set_morph_str(m)?;
                }
            }
        }
        if let Some(ref lemmas) = dict.lemmas {
            ensure_len("LEMMA", lemmas.len(), n_tokens)?;
            for (i, lemma) in lemmas.iter().enumerate() {
                if !lemma.is_empty()
                    && let Some(mut tok) = reference.token_mut(i)
                {
                    tok.set_lemma_str(lemma)?;
                }
            }
        }
        if let Some(ref deps) = dict.deps {
            ensure_len("DEP", deps.len(), n_tokens)?;
            for (i, dep_opt) in deps.iter().enumerate() {
                if let Some(dep) = dep_opt
                    && !dep.is_empty()
                    && let Some(mut tok) = reference.token_mut(i)
                {
                    tok.set_dep_str(dep)?;
                }
            }
        }

        if let Some(ref heads) = dict.heads {
            ensure_len("HEAD", heads.len(), n_tokens)?;
            if dict.sent_starts.is_some() {
                diag::emit_debug(
                    "W092",
                    "Ignoring annotations for sentence starts, as dependency heads are set.",
                );
            }
            for (i, head_opt) in heads.iter().enumerate() {
                if let Some(h) = head_opt {
                    if *h >= n_tokens {
                        return Err(SpacyError::domain(
                            "E035",
                            format!("HEAD index {h} is out of bounds for Doc length {n_tokens}."),
                        ));
                    }
                    reference.set_head(i, *h)?;
                }
            }
            reference.set_sent_starts_from_heads();
        } else if let Some(ref sent_starts) = dict.sent_starts {
            ensure_len("SENT_START", sent_starts.len(), n_tokens)?;
            for (i, &ss) in sent_starts.iter().enumerate() {
                if let Some(mut tok) = reference.token_mut(i) {
                    tok.set_sent_start(ss)?;
                }
            }
        }

        // Apply entities.
        if let Some(ref entities) = dict.entities {
            match entities {
                EntityAnnotations::Offsets(offsets) => {
                    if offsets.is_empty() {
                        reference.set_ents(&[], SetEntsDefault::Outside)?;
                    } else {
                        let refs: Vec<(usize, usize, &str)> = offsets
                            .iter()
                            .map(|(s, e, l)| (*s, *e, l.as_str()))
                            .collect();
                        let biluo = offsets_to_biluo_tags(&reference, &refs)?;
                        apply_biluo_to_doc(&mut reference, &biluo)?;
                    }
                }
                EntityAnnotations::Tags(tags) => {
                    if tags.is_empty() {
                        reference.set_ents(&[], SetEntsDefault::Outside)?;
                    } else {
                        apply_biluo_to_doc(&mut reference, tags)?;
                    }
                }
            }
        }

        // Apply links (`ENT_KB_ID`).
        if !dict.links.is_empty() {
            let mut starts: BTreeMap<usize, usize> = BTreeMap::new();
            let mut ends: BTreeMap<usize, usize> = BTreeMap::new();
            for token in reference.iter() {
                starts.insert(token.idx(), token.i());
                ends.insert(token.idx() + token.len(), token.i());
            }
            for (&(start_char, end_char), kb_map) in &dict.links {
                let true_kbs: Vec<&str> = kb_map
                    .iter()
                    .filter_map(|(k, &v)| {
                        if (v - 1.0).abs() < f64::EPSILON {
                            Some(k.as_str())
                        } else {
                            None
                        }
                    })
                    .collect();
                if true_kbs.len() > 1 {
                    return Err(SpacyError::domain(
                        "E980",
                        "Each link annotation should refer to a dictionary with at most one true (1.0) KB ID.",
                    ));
                }
                if let Some(&kb_id) = true_kbs.first() {
                    let (Some(&start_tok), Some(&end_tok)) =
                        (starts.get(&start_char), ends.get(&end_char))
                    else {
                        return Err(SpacyError::domain(
                            "E981",
                            format!(
                                "The offsets ({start_char}, {end_char}) for 'links' could not be aligned to token boundaries."
                            ),
                        ));
                    };
                    if start_tok > end_tok {
                        return Err(SpacyError::domain(
                            "E981",
                            format!(
                                "Reversed link offsets ({start_char}, {end_char}) could not be aligned."
                            ),
                        ));
                    }
                    for tok_i in start_tok..=end_tok {
                        if let Some(mut tok) = reference.token_mut(tok_i) {
                            tok.set_ent_kb_id_str(kb_id)?;
                        }
                    }
                }
            }
        }

        // Apply spans.
        for (key, span_tuples) in &dict.spans {
            let mut records = Vec::with_capacity(span_tuples.len());
            for (start_char, end_char, label, kb_id) in span_tuples {
                let Some(span) =
                    reference.char_span(*start_char, *end_char, AlignmentMode::Strict)?
                else {
                    return Err(SpacyError::domain(
                        "E879",
                        format!(
                            "Span offsets ({start_char}, {end_char}) in group '{key}' do not align with token boundaries."
                        ),
                    ));
                };
                let label_id = if label.is_empty() {
                    0
                } else {
                    reference.vocab().strings().add(label)?
                };
                let kb_hash = if kb_id.is_empty() {
                    0
                } else {
                    reference.vocab().strings().add(kb_id)?
                };
                records.push(SpanRecord {
                    start: span.start(),
                    end: span.end(),
                    label: label_id,
                    kb_id: kb_hash,
                    id: 0,
                });
            }
            reference.set_span_group(key.clone(), SpanGroup::with_spans(key.clone(), records))?;
        }

        // Apply cats.
        for (k, &v) in &dict.cats {
            reference.cats_mut().insert(k.clone(), v);
        }

        Self::new(predicted, reference)
    }

    /// Export this [`Example`]'s reference annotations as an [`ExampleDict`].
    pub fn to_dict(&self) -> Result<ExampleDict> {
        let mut words = Vec::with_capacity(self.reference.len());
        let mut spaces = Vec::with_capacity(self.reference.len());
        let mut tags = Vec::with_capacity(self.reference.len());
        let mut lemmas = Vec::with_capacity(self.reference.len());
        let mut pos = Vec::with_capacity(self.reference.len());
        let mut morphs = Vec::with_capacity(self.reference.len());
        let mut heads = Vec::with_capacity(self.reference.len());
        let mut deps = Vec::with_capacity(self.reference.len());
        let mut sent_starts = Vec::with_capacity(self.reference.len());

        for tok in self.reference.iter() {
            words.push(tok.text().to_string());
            spaces.push(!tok.whitespace_().is_empty());
            tags.push(tok.tag_()?.to_string());
            lemmas.push(tok.lemma_()?.to_string());
            pos.push(tok.pos_().to_string());
            morphs.push(tok.morph()?.to_string());
            heads.push(Some(tok.head().i()));
            deps.push(Some(tok.dep_()?.to_string()));
            sent_starts.push(Some(tok.is_sent_start().unwrap_or(false)));
        }

        let biluo = doc_to_biluo_tags(&self.reference, "O")?;

        let mut spans: BTreeMap<String, Vec<(usize, usize, String, String)>> = BTreeMap::new();
        for (key, group) in self.reference.spans() {
            let mut tuples = Vec::with_capacity(group.len());
            for span in group.iter_on(&self.reference)? {
                tuples.push((
                    span.start_char(),
                    span.end_char(),
                    span.label_()?.to_string(),
                    span.kb_id_()?.to_string(),
                ));
            }
            spans.insert(key.clone(), tuples);
        }

        let mut links: BTreeMap<(usize, usize), BTreeMap<String, f64>> = BTreeMap::new();
        for ent in self.reference.ents() {
            let kb = ent.kb_id_()?.to_string();
            if !kb.is_empty() {
                let mut inner = BTreeMap::new();
                inner.insert(kb, 1.0);
                links.insert((ent.start_char(), ent.end_char()), inner);
            }
        }

        Ok(ExampleDict {
            text: Some(self.reference.text().to_string()),
            words: Some(words),
            spaces: Some(spaces),
            sent_starts: Some(sent_starts),
            tags: Some(tags),
            pos: Some(pos),
            morphs: Some(morphs),
            lemmas: Some(lemmas),
            heads: Some(heads),
            deps: Some(deps),
            entities: Some(EntityAnnotations::Tags(biluo)),
            links,
            cats: self.reference.cats().clone(),
            spans,
        })
    }

    /// Borrow the cached [`Alignment`] between `predicted` and `reference`.
    #[must_use]
    pub const fn alignment(&self) -> &Alignment {
        &self.alignment
    }

    /// Recompute [`Alignment`] after retokenization or modification using [`Alignment::from_strings`].
    pub fn realign(&mut self) {
        let words_x: Vec<&str> = self.predicted.iter().map(|t| t.text()).collect();
        let words_y: Vec<&str> = self.reference.iter().map(|t| t.text()).collect();
        self.alignment = Alignment::from_strings(&words_x, &words_y);
    }

    /// Strictly recompute [`Alignment`], returning `E949` if non-whitespace texts diverged.
    pub fn try_realign(&mut self) -> Result<()> {
        let words_x: Vec<&str> = self.predicted.iter().map(|t| t.text()).collect();
        let words_y: Vec<&str> = self.reference.iter().map(|t| t.text()).collect();
        self.alignment = Alignment::from_strings_strict(&words_x, &words_y)?;
        Ok(())
    }

    /// Return the predicted document's text.
    #[must_use]
    pub fn text(&self) -> &str {
        self.predicted.text()
    }

    /// Return the number of tokens in `predicted`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.predicted.len()
    }

    /// Return `true` if `predicted` has zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.predicted.is_empty()
    }

    /// Split this [`Example`] into per-sentence [`Example`] instances based on `reference.sents`.
    pub fn split_sents(&self) -> Result<Vec<Example>> {
        if !self.reference.has_annotation(AttrId::SentStart) {
            return Ok(vec![self.clone()]);
        }

        let mut seen: BTreeSet<usize> = BTreeSet::new();
        let mut out = Vec::new();
        for y_sent in self.reference.sents()? {
            let raw_indices = self.alignment.y2x_range(y_sent.start(), y_sent.end());
            let indices: Vec<usize> = raw_indices
                .iter()
                .filter_map(|&idx| usize::try_from(idx).ok())
                .filter(|idx| !seen.contains(idx))
                .collect();
            if let (Some(&first), Some(&last)) = (indices.first(), indices.last()) {
                let x_sent = self.predicted.slice(first, last + 1)?;
                out.push(Example::new(x_sent.as_doc(false)?, y_sent.as_doc(false)?)?);
                for idx in indices {
                    seen.insert(idx);
                }
            }
        }
        Ok(out)
    }

    /// Return gold token attribute integer values aligned to `predicted` token positions.
    ///
    /// Matches `Example.get_aligned(field, as_string=False)`: 1-to-1 alignments yield the gold
    /// value, many-to-1 alignments collapse to that value iff all aligned gold tokens agree, and
    /// unaligned or conflicting positions yield `None`.
    #[must_use]
    pub fn get_aligned_attr(&self, attr: AttrId) -> Vec<Option<u64>> {
        let Ok(gold_values) = self.reference.to_array_single(attr) else {
            return vec![None; self.predicted.len()];
        };

        let mut output = vec![None; self.predicted.len()];
        for (i, slot) in output.iter_mut().enumerate() {
            let aligned = self.alignment.x2y_at(i);
            if aligned.is_empty() {
                continue;
            }
            let mut first_val: Option<u64> = None;
            let mut all_same = true;
            for &y_idx_i32 in aligned {
                let Ok(y_idx) = usize::try_from(y_idx_i32) else {
                    all_same = false;
                    break;
                };
                let Some(&val) = gold_values.get(y_idx) else {
                    all_same = false;
                    break;
                };
                match first_val {
                    None => first_val = Some(val),
                    Some(prev) if prev != val => {
                        all_same = false;
                        break;
                    }
                    Some(_) => {}
                }
            }
            if all_same {
                *slot = first_val;
            }
        }
        output
    }

    /// Return gold token attribute string values aligned to `predicted` token positions.
    pub fn get_aligned_strings(&self, attr: AttrId) -> Result<Vec<Option<String>>> {
        let ids = self.get_aligned_attr(attr);
        let strings = self.reference.vocab().strings();
        let mut out = Vec::with_capacity(ids.len());
        for opt_id in ids {
            match opt_id {
                None => out.push(None),
                Some(id) => {
                    let text = match attr {
                        AttrId::Pos => Pos::from_u64(id).map_or("", Pos::as_str).to_string(),
                        AttrId::EntIob => match id {
                            1 => String::from("I"),
                            2 => String::from("O"),
                            3 => String::from("B"),
                            _ => String::new(),
                        },
                        _ => strings.get(id)?.to_string(),
                    };
                    out.push(Some(text));
                }
            }
        }
        Ok(out)
    }

    /// Return aligned `(x_ents, biluo_tags)` for named entity recognition.
    #[must_use]
    pub fn get_aligned_ents_and_ner(&self) -> (Vec<SpanRecord>, Vec<Option<String>>) {
        if !self.reference.has_annotation(AttrId::EntIob) {
            return (Vec::new(), vec![None; self.predicted.len()]);
        }

        let y_ents: Vec<SpanRecord> = self
            .reference
            .ents()
            .into_iter()
            .map(SpanRecord::from_span)
            .collect();
        let x_ents = self.get_aligned_spans_y2x(&y_ents, false);

        let mut offsets_owned: Vec<(usize, usize, String)> = Vec::with_capacity(x_ents.len());
        for rec in &x_ents {
            if let Ok(span) = self.predicted.slice(rec.start, rec.end)
                && let Ok(label) = self.predicted.vocab().strings().get(rec.label)
            {
                offsets_owned.push((span.start_char(), span.end_char(), label.to_string()));
            }
        }
        let offset_refs: Vec<(usize, usize, &str)> = offsets_owned
            .iter()
            .map(|(s, e, l)| (*s, *e, l.as_str()))
            .collect();

        let raw_tags = offsets_to_biluo_tags_with_missing(&self.predicted, &offset_refs, "-")
            .unwrap_or_else(|_| vec![String::from("-"); self.predicted.len()]);

        let mut x_tags: Vec<Option<String>> = raw_tags
            .into_iter()
            .map(|t| if t == "-" { None } else { Some(t) })
            .collect();

        let aligned_iob = self.get_aligned_attr(AttrId::EntIob);
        for (i, slot) in x_tags.iter_mut().enumerate() {
            if slot.is_none() {
                let is_gold_o = aligned_iob.get(i).copied().flatten() == Some(ENT_IOB_OUTSIDE);
                let is_space = self.predicted.get(i).is_some_and(|t| t.is_space());
                if is_gold_o || is_space {
                    *slot = Some(String::from("O"));
                }
            }
        }

        (x_ents, x_tags)
    }

    /// Return aligned per-token BILUO NER tags (`None` for missing/unaligned tokens).
    #[must_use]
    pub fn get_aligned_ner(&self) -> Vec<Option<String>> {
        self.get_aligned_ents_and_ner().1
    }

    /// Return aligned dependency `(heads, deps)` for `predicted`, optionally projectivizing
    /// non-projective gold trees with Nivre & Nilsson (2005) `||` decoration.
    pub fn get_aligned_parse(&self, projectivize: bool) -> Result<AlignedParse> {
        let mut heads: Vec<usize> = Vec::with_capacity(self.reference.len());
        let mut deps: Vec<String> = Vec::with_capacity(self.reference.len());
        let mut has_deps: Vec<bool> = Vec::with_capacity(self.reference.len());
        let mut has_heads: Vec<bool> = Vec::with_capacity(self.reference.len());

        let doc_has_head = self.reference.has_annotation(AttrId::Head);
        for tok in self.reference.iter() {
            heads.push(tok.head().i());
            deps.push(tok.dep_()?.to_string());
            has_deps.push(tok.dep() != 0);
            has_heads.push(doc_has_head);
        }

        if projectivize && !heads.is_empty() {
            let (proj_heads, proj_deps) = projectivize_parse(&heads, &deps)?;
            for i in 0..heads.len() {
                if has_heads[i] {
                    heads[i] = proj_heads[i];
                }
                if has_deps[i] {
                    deps[i] = proj_deps[i].clone();
                }
            }
        }

        let mut aligned_heads: Vec<Option<usize>> = vec![None; self.predicted.len()];
        let mut aligned_deps: Vec<Option<String>> = vec![None; self.predicted.len()];

        for cand_i in 0..self.predicted.len() {
            let c2g = self.alignment.x2y_at(cand_i);
            if c2g.len() != 1 {
                continue;
            }
            let Ok(gold_i) = usize::try_from(c2g[0]) else {
                continue;
            };
            if gold_i >= heads.len() {
                continue;
            }
            aligned_deps[cand_i] = Some(deps[gold_i].clone());
            let gold_head_i = heads[gold_i];
            let g2c = self.alignment.y2x_at(gold_head_i);
            if g2c.len() == 1
                && let Ok(cand_head_i) = usize::try_from(g2c[0])
            {
                aligned_heads[cand_i] = Some(cand_head_i);
            }
        }

        Ok((aligned_heads, aligned_deps))
    }

    /// Return aligned `SENT_START` flags for `predicted` (`None` if reference lacks sentence starts).
    #[must_use]
    pub fn get_aligned_sent_starts(&self) -> Vec<Option<bool>> {
        if !self.reference.has_annotation(AttrId::SentStart) {
            return vec![None; self.predicted.len()];
        }
        let Ok(sents) = self.reference.sents() else {
            return vec![None; self.predicted.len()];
        };
        let mut sent_starts = vec![Some(false); self.predicted.len()];
        for y_sent in sents {
            let aligned = self.alignment.y2x_at(y_sent.start());
            if let Some(&first_i32) = aligned.first()
                && let Ok(x_start) = usize::try_from(first_i32)
                && x_start < sent_starts.len()
            {
                sent_starts[x_start] = Some(true);
            }
        }
        sent_starts
    }

    /// Project spans from `predicted` (`x`) onto `reference` (`y`).
    #[must_use]
    pub fn get_aligned_spans_x2y(
        &self,
        x_spans: &[SpanRecord],
        allow_overlap: bool,
    ) -> Vec<SpanRecord> {
        align_spans_direction(
            &self.predicted,
            &self.reference,
            x_spans,
            |s, e| self.alignment.x2y_range(s, e),
            allow_overlap,
        )
    }

    /// Project spans from `reference` (`y`) onto `predicted` (`x`).
    #[must_use]
    pub fn get_aligned_spans_y2x(
        &self,
        y_spans: &[SpanRecord],
        allow_overlap: bool,
    ) -> Vec<SpanRecord> {
        align_spans_direction(
            &self.reference,
            &self.predicted,
            y_spans,
            |s, e| self.alignment.y2x_range(s, e),
            allow_overlap,
        )
    }

    /// Return predicted entity spans whose character boundaries (and optionally labels) match
    /// reference entities.
    #[must_use]
    pub fn get_matching_ents(&self, check_label: bool) -> Vec<SpanRecord> {
        let mut gold: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for ent in self.reference.ents() {
            gold.insert((ent.start_char(), ent.end_char()), ent.label());
        }
        let mut keep = Vec::new();
        for ent in self.predicted.ents() {
            let key = (ent.start_char(), ent.end_char());
            if let Some(&gold_label) = gold.get(&key)
                && (!check_label || ent.label() == gold_label)
            {
                keep.push(SpanRecord::from_span(ent));
            }
        }
        keep
    }
}

fn ensure_len(field: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        return Err(SpacyError::domain(
            "E973",
            format!("Field '{field}' length {got} does not match token count {expected}."),
        ));
    }
    Ok(())
}

fn apply_biluo_to_doc(doc: &mut Doc, tags: &[String]) -> Result<()> {
    let refs: Vec<&str> = tags.iter().map(String::as_str).collect();
    let spans = biluo_tags_to_spans(doc, &refs)?;
    let mut entities = Vec::new();
    let mut missing = Vec::new();
    for rec in spans {
        if rec.label != 0 {
            entities.push(rec);
        } else {
            missing.push(rec);
        }
    }
    doc.set_ents_full(&entities, &[], &missing, &[], SetEntsDefault::Outside)
}

fn align_spans_direction<'a, F>(
    src_doc: &Doc,
    dst_doc: &Doc,
    spans: &[SpanRecord],
    range_fn: F,
    allow_overlap: bool,
) -> Vec<SpanRecord>
where
    F: Fn(usize, usize) -> &'a [i32],
{
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();

    for span in spans {
        let Ok(src_span) = src_doc.slice(span.start, span.end) else {
            continue;
        };
        let raw_indices = range_fn(span.start, span.end);
        let indices: Vec<usize> = raw_indices
            .iter()
            .filter_map(|&idx| usize::try_from(idx).ok())
            .filter(|idx| allow_overlap || !seen.contains(idx))
            .collect();
        let (Some(&first), Some(&last)) = (indices.first(), indices.last()) else {
            continue;
        };
        let Ok(dst_span) = dst_doc.slice(first, last + 1) else {
            continue;
        };
        let target_text = normalize_span_text(src_span.text());
        let our_text = normalize_span_text(dst_span.text());
        if our_text == target_text {
            out.push(SpanRecord {
                start: first,
                end: last + 1,
                label: span.label,
                kb_id: span.kb_id,
                id: span.id,
            });
            for idx in indices {
                seen.insert(idx);
            }
        }
    }
    out
}

fn normalize_span_text(s: &str) -> String {
    s.to_lowercase()
        .trim()
        .chars()
        .filter(|&c| c != ' ')
        .collect()
}

/// Nivre & Nilsson (2005) HEAD-scheme projectivization matching
/// `spacy/pipeline/_parser_internals/nonproj.pyx::projectivize`.
pub fn projectivize_parse(heads: &[usize], labels: &[String]) -> Result<(Vec<usize>, Vec<String>)> {
    if heads.len() != labels.len() {
        return Err(SpacyError::domain(
            "E082",
            format!(
                "Error projectivizing parse: number of heads ({}) does not match number of labels ({}).",
                heads.len(),
                labels.len()
            ),
        ));
    }
    for (i, &h) in heads.iter().enumerate() {
        if h >= heads.len() {
            return Err(SpacyError::domain(
                "E082",
                format!(
                    "Head index {h} at token {i} is out of bounds for length {}.",
                    heads.len()
                ),
            ));
        }
    }

    let mut proj_heads = heads.to_vec();
    let Some(mut smallest) = find_smallest_nonproj_arc(&proj_heads)? else {
        return Ok((proj_heads, labels.to_vec()));
    };

    let max_lifts = heads.len().saturating_mul(heads.len()).saturating_add(1);
    let mut lifts = 0usize;
    while lifts < max_lifts {
        let head = proj_heads[smallest];
        let ghead = proj_heads[head];
        let new_head = if head != ghead { ghead } else { smallest };
        proj_heads[smallest] = new_head;
        lifts += 1;
        match find_smallest_nonproj_arc(&proj_heads)? {
            Some(next) => smallest = next,
            None => break,
        }
    }

    let mut deco_labels = Vec::with_capacity(labels.len());
    for (token_id, &orig_head) in heads.iter().enumerate() {
        if orig_head != proj_heads[token_id] {
            deco_labels.push(format!(
                "{}{NONPROJ_DELIMITER}{}",
                labels[token_id], labels[orig_head]
            ));
        } else {
            deco_labels.push(labels[token_id].clone());
        }
    }

    Ok((proj_heads, deco_labels))
}

fn find_smallest_nonproj_arc(heads: &[usize]) -> Result<Option<usize>> {
    let mut smallest_size = usize::MAX;
    let mut smallest_arc: Option<usize> = None;

    for (token_id, &head) in heads.iter().enumerate() {
        let size = token_id.abs_diff(head);
        if size < smallest_size && is_nonproj_arc(token_id, heads)? {
            smallest_size = size;
            smallest_arc = Some(token_id);
        }
    }
    Ok(smallest_arc)
}

fn is_nonproj_arc(token_id: usize, heads: &[usize]) -> Result<bool> {
    let head = heads[token_id];
    if head == token_id {
        return Ok(false);
    }
    let (start, end) = if head < token_id {
        (head + 1, token_id)
    } else {
        (token_id + 1, head)
    };
    for k in start..end {
        if !has_head_as_ancestor(k, head, heads)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn has_head_as_ancestor(token_id: usize, head: usize, heads: &[usize]) -> Result<bool> {
    let mut ancestor = token_id;
    let mut seen = BTreeSet::new();
    seen.insert(ancestor);
    loop {
        let next = heads[ancestor];
        if next == head {
            return Ok(true);
        }
        if next == ancestor {
            return Ok(false);
        }
        ancestor = next;
        if !seen.insert(ancestor) {
            return Err(SpacyError::domain(
                "E082",
                format!("Found cycle in dependency graph: {heads:?}"),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spacy_core::vocab::Vocab;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn example_and_dict_are_send_and_sync() {
        assert_send_sync::<Example>();
        assert_send_sync::<ExampleDict>();
        assert_send_sync::<EntityAnnotations>();
    }

    #[test]
    fn example_from_dict_to_dict_and_aligned_queries() {
        let vocab = Arc::new(Vocab::new());
        let predicted = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "expanded", "in", "New", "York", "."],
            Some(&[true, true, true, true, false, false]),
        )
        .unwrap();

        let json = r#"{
            "words": ["Apple", "expanded", "in", "New", "York", "."],
            "spaces": [true, true, true, true, false, false],
            "tags": ["NNP", "VBD", "IN", "NNP", "NNP", "."],
            "pos": ["PROPN", "VERB", "ADP", "PROPN", "PROPN", "PUNCT"],
            "lemmas": ["Apple", "expand", "in", "New", "York", "."],
            "heads": [1, 1, 1, 4, 2, 1],
            "deps": ["nsubj", "ROOT", "prep", "compound", "pobj", "punct"],
            "entities": [[0, 5, "ORG"], [18, 26, "GPE"]],
            "links": {"0:5": {"Q312": 1.0, "Q999": 0.0}},
            "cats": {"TECH": 1.0, "SPORTS": 0.0},
            "spans": {"sc": [[18, 26, "LOC"]]}
        }"#;
        let dict = ExampleDict::from_json_str(json).unwrap();
        let ex = Example::from_dict(predicted, &dict).unwrap();

        assert_eq!(
            ex.get_aligned_strings(AttrId::Pos).unwrap(),
            vec![
                Some(String::from("PROPN")),
                Some(String::from("VERB")),
                Some(String::from("ADP")),
                Some(String::from("PROPN")),
                Some(String::from("PROPN")),
                Some(String::from("PUNCT")),
            ]
        );
        assert_eq!(
            ex.get_aligned_ner(),
            vec![
                Some(String::from("U-ORG")),
                Some(String::from("O")),
                Some(String::from("O")),
                Some(String::from("B-GPE")),
                Some(String::from("L-GPE")),
                Some(String::from("O")),
            ]
        );
        let (heads, deps) = ex.get_aligned_parse(true).unwrap();
        assert_eq!(
            heads,
            vec![Some(1), Some(1), Some(1), Some(4), Some(2), Some(1)]
        );
        assert_eq!(deps[0].as_deref(), Some("nsubj"));
        assert_eq!(
            ex.reference.get(0).unwrap().ent_kb_id_().unwrap().as_ref(),
            "Q312"
        );
        assert_eq!(ex.reference.cats().get("TECH"), Some(&1.0));

        let round = ex.to_dict().unwrap();
        let round_json = round.to_json_str().unwrap();
        let reparsed = ExampleDict::from_json_str(&round_json).unwrap();
        assert_eq!(reparsed.cats, dict.cats);

        let ext = round.to_ext_value();
        let from_ext = ExampleDict::from_ext_value(&ext).unwrap();
        assert_eq!(from_ext.words, round.words);
    }

    #[test]
    fn example_split_sents_and_projectivize_nonproj() {
        let vocab = Arc::new(Vocab::new());
        let predicted = Doc::from_words(
            Arc::clone(&vocab),
            &["Hi", "there", "It", "works"],
            Some(&[true, true, true, false]),
        )
        .unwrap();
        let dict = ExampleDict {
            words: Some(vec![
                String::from("Hi"),
                String::from("there"),
                String::from("It"),
                String::from("works"),
            ]),
            spaces: Some(vec![true, true, true, false]),
            sent_starts: Some(vec![Some(true), Some(false), Some(true), Some(false)]),
            ..ExampleDict::new()
        };
        let ex = Example::from_dict(predicted, &dict).unwrap();
        let sents = ex.split_sents().unwrap();
        assert_eq!(sents.len(), 2);
        assert_eq!(sents[0].text(), "Hi there");
        assert_eq!(sents[1].text(), "It works");

        // Non-projective tree: 0->2, 1->3, 2->2 (ROOT), 3->2
        let (p_heads, p_deps) = projectivize_parse(
            &[2, 3, 2, 2],
            &[
                String::from("a"),
                String::from("b"),
                String::from("ROOT"),
                String::from("c"),
            ],
        )
        .unwrap();
        assert_eq!(p_heads, vec![2, 2, 2, 2]);
        assert_eq!(p_deps, vec!["a", "b||c", "ROOT", "c"]);
    }
}
