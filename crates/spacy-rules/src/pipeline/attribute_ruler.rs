//! Rule-based token attribute exception component (`AttributeRuler`) matching
//! `spacy/pipeline/attributeruler.py` (`DQ-101`, `DQ-103`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::{Doc, ExtValue, TokenAttrValue};
use spacy_core::typedefs::HashId;
use spacy_core::util::{BytesGetter, ensure_path, to_bytes_map};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_loads, msgpack_dumps, msgpack_loads};
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};

use crate::matcher::{
    Match, MatchOptions, Matcher, TokenPattern, parse_token_patterns_from_ext_value,
    token_patterns_to_ext_value,
};

// DD:DQ-101 — Separate &mut self pattern mutation from &self Send + Sync inference with typed + JSON I/O and no external types.
// DD:DQ-103 — Implement AttributeRuler with Matcher, index offset TokenMut updates, load_from_tag_map, load_from_morph_rules, and strict validation.

/// Single rule entry mapping one or more token patterns to target token attribute updates.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeRulerRule {
    /// One or more token pattern sequences matched by the internal [`Matcher`].
    pub patterns: Vec<Vec<TokenPattern>>,
    /// Standard token attributes to assign at `index` within each matched span.
    pub attrs: BTreeMap<AttrId, TokenAttrValue>,
    /// Optional custom extension attributes (`"_"`) assigned via `TokenMut::ext_mut()`.
    pub ext_attrs: BTreeMap<String, ExtValue>,
    /// Token offset within the matched span (negative indices count from the end of the span).
    pub index: isize,
}

impl AttributeRulerRule {
    /// Construct a new [`AttributeRulerRule`] with no custom extension attributes.
    #[must_use]
    pub fn new(
        patterns: Vec<Vec<TokenPattern>>,
        attrs: BTreeMap<AttrId, TokenAttrValue>,
        index: isize,
    ) -> Self {
        Self {
            patterns,
            attrs,
            ext_attrs: BTreeMap::new(),
            index,
        }
    }

    /// Attach custom `"_"` extension attributes to this rule.
    #[must_use]
    pub fn with_ext_attrs(mut self, ext_attrs: BTreeMap<String, ExtValue>) -> Self {
        self.ext_attrs = ext_attrs;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AttributeRulerRuleWire {
    patterns: Vec<ExtValue>,
    attrs: BTreeMap<String, ExtValue>,
    index: isize,
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

fn validate_ent_iob_str(s: &str) -> Result<u8> {
    match s {
        "" => Ok(0),
        "I" => Ok(1),
        "O" => Ok(2),
        "B" => Ok(3),
        _ => Err(SpacyError::domain(
            "E1025",
            format!("Invalid ENT_IOB value '{s}'. Expected '', 'I', 'O', or 'B'."),
        )),
    }
}

fn validate_ent_iob_int(v: i64) -> Result<u8> {
    match v {
        0..=3 => Ok(v as u8),
        _ => Err(SpacyError::domain(
            "E1025",
            format!("Invalid ENT_IOB integer value '{v}'. Expected 0..=3."),
        )),
    }
}

fn validate_attr_entry(vocab: &Vocab, attr: AttrId, val: &TokenAttrValue) -> Result<()> {
    match attr {
        AttrId::Pos => match val {
            TokenAttrValue::Pos(_) => Ok(()),
            TokenAttrValue::Text(s) => Pos::from_name(s).map(|_| ()).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown universal POS tag '{s}'"))
            }),
            TokenAttrValue::Id(id) => Pos::from_u64(*id).map(|_| ()).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown universal POS id '{id}'"))
            }),
            _ => Err(SpacyError::InvalidInput(String::from(
                "AttributeRuler POS attribute requires Pos, Text, or Id value",
            ))),
        },
        AttrId::Tag
        | AttrId::Lemma
        | AttrId::Dep
        | AttrId::Norm
        | AttrId::EntType
        | AttrId::EntId
        | AttrId::EntKbId => match val {
            TokenAttrValue::Text(_) | TokenAttrValue::Id(_) => Ok(()),
            _ => Err(SpacyError::InvalidInput(format!(
                "AttributeRuler '{}' attribute requires Text or Id value",
                attr.as_str()
            ))),
        },
        AttrId::Morph => match val {
            TokenAttrValue::Morph(s) | TokenAttrValue::Text(s) => {
                vocab.morphology().add(s)?;
                Ok(())
            }
            TokenAttrValue::Id(_) => Ok(()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "AttributeRuler MORPH attribute requires Morph, Text, or Id value",
            ))),
        },
        AttrId::SentStart => match val {
            TokenAttrValue::Bool(_) => Ok(()),
            TokenAttrValue::Int(v) if matches!(*v, -1..=1) => Ok(()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "AttributeRuler SENT_START attribute requires Bool or Int (-1, 0, 1)",
            ))),
        },
        AttrId::EntIob => match val {
            TokenAttrValue::Text(s) => validate_ent_iob_str(s).map(|_| ()),
            TokenAttrValue::Int(v) => validate_ent_iob_int(*v).map(|_| ()),
            TokenAttrValue::Id(v) => i64::try_from(*v)
                .map_err(|_| {
                    SpacyError::domain(
                        "E1025",
                        format!("Invalid ENT_IOB value '{v}'. Expected 0..=3."),
                    )
                })
                .and_then(validate_ent_iob_int)
                .map(|_| ()),
            _ => Err(SpacyError::InvalidInput(String::from(
                "AttributeRuler ENT_IOB attribute requires Text, Int, or Id value",
            ))),
        },
        _ => Err(SpacyError::InvalidInput(format!(
            "unsupported AttributeRuler target attribute '{}'",
            attr.as_str()
        ))),
    }
}

fn ext_to_token_attr_value(attr: AttrId, val: &ExtValue) -> Result<TokenAttrValue> {
    match attr {
        AttrId::Pos => match val {
            ExtValue::String(s) => Ok(TokenAttrValue::Text(s.clone())),
            ExtValue::Int(n) => {
                let raw = u64::try_from(*n).map_err(|_| {
                    SpacyError::InvalidInput(format!("invalid negative POS id '{n}'"))
                })?;
                Ok(TokenAttrValue::Id(raw))
            }
            other => Err(SpacyError::InvalidInput(format!(
                "invalid value for POS attribute: {other:?}"
            ))),
        },
        AttrId::Morph => match val {
            ExtValue::String(s) => Ok(TokenAttrValue::Morph(s.clone())),
            ExtValue::Int(n) => {
                let raw = u64::try_from(*n).map_err(|_| {
                    SpacyError::InvalidInput(format!("invalid negative MORPH id '{n}'"))
                })?;
                Ok(TokenAttrValue::Id(raw))
            }
            other => Err(SpacyError::InvalidInput(format!(
                "invalid value for MORPH attribute: {other:?}"
            ))),
        },
        AttrId::SentStart => match val {
            ExtValue::Bool(b) => Ok(TokenAttrValue::Bool(*b)),
            ExtValue::Int(n) => Ok(TokenAttrValue::Int(*n)),
            other => Err(SpacyError::InvalidInput(format!(
                "invalid value for SENT_START attribute: {other:?}"
            ))),
        },
        AttrId::EntIob => match val {
            ExtValue::String(s) => Ok(TokenAttrValue::Text(s.clone())),
            ExtValue::Int(n) => Ok(TokenAttrValue::Int(*n)),
            other => Err(SpacyError::InvalidInput(format!(
                "invalid value for ENT_IOB attribute: {other:?}"
            ))),
        },
        AttrId::Tag
        | AttrId::Lemma
        | AttrId::Dep
        | AttrId::Norm
        | AttrId::EntType
        | AttrId::EntId
        | AttrId::EntKbId => match val {
            ExtValue::String(s) => Ok(TokenAttrValue::Text(s.clone())),
            ExtValue::Int(n) => {
                let raw = u64::try_from(*n).map_err(|_| {
                    SpacyError::InvalidInput(format!(
                        "invalid negative id '{n}' for attribute '{}'",
                        attr.as_str()
                    ))
                })?;
                Ok(TokenAttrValue::Id(raw))
            }
            other => Err(SpacyError::InvalidInput(format!(
                "invalid value for '{}' attribute: {other:?}",
                attr.as_str()
            ))),
        },
        _ => Err(SpacyError::InvalidInput(format!(
            "unsupported AttributeRuler target attribute '{}'",
            attr.as_str()
        ))),
    }
}

fn token_attr_value_to_ext(val: &TokenAttrValue) -> ExtValue {
    match val {
        TokenAttrValue::Id(id) => ExtValue::Int(*id as i64),
        TokenAttrValue::Text(s) | TokenAttrValue::Morph(s) => ExtValue::String(s.clone()),
        TokenAttrValue::Pos(p) => ExtValue::String(p.as_str().to_string()),
        TokenAttrValue::Bool(b) => ExtValue::Bool(*b),
        TokenAttrValue::Int(n) => ExtValue::Int(*n),
    }
}

fn parse_attrs_map(
    raw_attrs: &BTreeMap<String, ExtValue>,
) -> Result<(BTreeMap<AttrId, TokenAttrValue>, BTreeMap<String, ExtValue>)> {
    let mut attrs = BTreeMap::new();
    let mut ext_attrs = BTreeMap::new();
    for (key, val) in raw_attrs {
        if key == "_" {
            let ExtValue::Map(ext_map) = val else {
                return Err(SpacyError::InvalidInput(format!(
                    "AttributeRuler '_' extension entry must be an object/map, found {val:?}"
                )));
            };
            for (ek, ev) in ext_map {
                ext_attrs.insert(ek.clone(), ev.clone());
            }
            continue;
        }
        let upper = key.to_ascii_uppercase();
        if upper == "TEXT" || upper == "ORTH" {
            return Err(SpacyError::InvalidInput(format!(
                "AttributeRuler cannot modify read-only attribute '{key}'"
            )));
        }
        let attr = AttrId::from_name(key).ok_or_else(|| {
            SpacyError::InvalidInput(format!("unsupported AttributeRuler attribute '{key}'"))
        })?;
        let typed_val = ext_to_token_attr_value(attr, val)?;
        attrs.insert(attr, typed_val);
    }
    Ok((attrs, ext_attrs))
}

fn split_tag_or_morph_attrs(
    vocab: &Vocab,
    raw: &BTreeMap<String, String>,
) -> Result<BTreeMap<AttrId, TokenAttrValue>> {
    let mut attrs: BTreeMap<AttrId, TokenAttrValue> = BTreeMap::new();
    let mut morph_feats: BTreeMap<String, String> = BTreeMap::new();

    for (key, val) in raw {
        let upper = key.to_ascii_uppercase();
        if upper == "TEXT" || upper == "ORTH" {
            return Err(SpacyError::InvalidInput(format!(
                "AttributeRuler cannot modify read-only attribute '{key}'"
            )));
        }
        if let Some(attr) = AttrId::from_name(key) {
            let typed = ext_to_token_attr_value(attr, &ExtValue::String(val.clone()))?;
            attrs.insert(attr, typed);
        } else {
            morph_feats.insert(key.clone(), val.clone());
        }
    }

    if let Some(TokenAttrValue::Morph(s) | TokenAttrValue::Text(s)) = attrs.get(&AttrId::Morph) {
        let morph_id = vocab.morphology().add(s)?;
        let normalized = vocab.strings().get(morph_id)?;
        attrs.insert(
            AttrId::Morph,
            TokenAttrValue::Morph(normalized.as_ref().to_string()),
        );
    } else if !morph_feats.is_empty() {
        let feats_str: String = morph_feats
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("|");
        let morph_id = vocab.morphology().add(&feats_str)?;
        let normalized = vocab.strings().get(morph_id)?;
        attrs.insert(
            AttrId::Morph,
            TokenAttrValue::Morph(normalized.as_ref().to_string()),
        );
    }

    Ok(attrs)
}

/// Rule-based token attribute exception pipeline component.
#[derive(Debug)]
pub struct AttributeRuler {
    vocab: Arc<Vocab>,
    name: String,
    matcher: Matcher,
    validate: bool,
    rules: Vec<AttributeRulerRule>,
    key_to_rule: BTreeMap<HashId, usize>,
}

impl AttributeRuler {
    /// Construct an [`AttributeRuler`] with `validate = false`.
    #[must_use]
    pub fn new(vocab: Arc<Vocab>, name: impl Into<String>) -> Self {
        Self::with_options(vocab, name, false)
    }

    /// Construct an [`AttributeRuler`] with explicit strict pattern `validate` option.
    #[must_use]
    pub fn with_options(vocab: Arc<Vocab>, name: impl Into<String>, validate: bool) -> Self {
        let matcher = Matcher::with_validate(Arc::clone(&vocab), validate);
        Self {
            vocab,
            name: name.into(),
            matcher,
            validate,
            rules: Vec::new(),
            key_to_rule: BTreeMap::new(),
        }
    }

    /// Return whether strict pattern validation is enabled.
    #[must_use]
    pub const fn validate(&self) -> bool {
        self.validate
    }

    /// Return all registered rules in insertion order.
    #[must_use]
    pub fn patterns(&self) -> &[AttributeRulerRule] {
        &self.rules
    }

    /// Return the number of registered rules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Return `true` if no rules are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Remove all registered rules and reset the internal [`Matcher`].
    pub fn clear(&mut self) {
        self.rules.clear();
        self.key_to_rule.clear();
        self.matcher = Matcher::with_validate(Arc::clone(&self.vocab), self.validate);
    }

    /// Register a rule mapping `patterns` to `attrs` at matched span offset `index`.
    pub fn add(
        &mut self,
        patterns: Vec<Vec<TokenPattern>>,
        attrs: BTreeMap<AttrId, TokenAttrValue>,
        index: isize,
    ) -> Result<()> {
        self.add_rule(AttributeRulerRule::new(patterns, attrs, index))
    }

    /// Register a full [`AttributeRulerRule`] (including optional `"_"` extension attributes).
    pub fn add_rule(&mut self, rule: AttributeRulerRule) -> Result<()> {
        for (&attr, val) in &rule.attrs {
            validate_attr_entry(&self.vocab, attr, val)?;
        }
        let ordinal = self.rules.len();
        let key = ordinal.to_string();
        let match_id = self.matcher.add(&key, rule.patterns.clone())?;
        self.key_to_rule.insert(match_id, ordinal);
        self.rules.push(rule);
        Ok(())
    }

    /// Register multiple [`AttributeRulerRule`] entries in order.
    pub fn add_patterns(&mut self, rules: Vec<AttributeRulerRule>) -> Result<()> {
        for rule in rules {
            self.add_rule(rule)?;
        }
        Ok(())
    }

    /// Parse and register rules from a JSON array of `{ "patterns": [...], "attrs": {...}, "index"?: 0 }` objects.
    pub fn add_patterns_from_json(&mut self, json_str: &str) -> Result<()> {
        let parsed: Vec<AttributeRulerRuleWire> = json_loads(json_str)?;
        self.add_wire_rules(&parsed)
    }

    fn add_wire_rules(&mut self, wire_rules: &[AttributeRulerRuleWire]) -> Result<()> {
        for wire in wire_rules {
            let mut patterns = Vec::with_capacity(wire.patterns.len());
            for pat_val in &wire.patterns {
                patterns.push(parse_token_patterns_from_ext_value(pat_val, self.validate)?);
            }
            let (attrs, ext_attrs) = parse_attrs_map(&wire.attrs)?;
            self.add_rule(
                AttributeRulerRule::new(patterns, attrs, wire.index).with_ext_attrs(ext_attrs),
            )?;
        }
        Ok(())
    }

    /// Load rules from a fine-grained tag map (`tag -> { POS / MORPH / UD features }`).
    pub fn load_from_tag_map(
        &mut self,
        tag_map: &BTreeMap<String, BTreeMap<String, String>>,
    ) -> Result<()> {
        for (tag, raw_attrs) in tag_map {
            let pattern = vec![TokenPattern::new().with_tag(tag.as_str())];
            let mut attrs = split_tag_or_morph_attrs(&self.vocab, raw_attrs)?;
            if let std::collections::btree_map::Entry::Vacant(slot) = attrs.entry(AttrId::Morph) {
                let empty_morph_id = self.vocab.morphology().add("")?;
                let empty_str = self.vocab.strings().get(empty_morph_id)?;
                slot.insert(TokenAttrValue::Morph(empty_str.as_ref().to_string()));
            }
            self.add(vec![pattern], attrs, 0)?;
        }
        Ok(())
    }

    /// Load rules from spaCy v2-style morph rules (`tag -> word -> { POS / LEMMA / MORPH / UD features }`).
    pub fn load_from_morph_rules(
        &mut self,
        morph_rules: &BTreeMap<String, BTreeMap<String, BTreeMap<String, String>>>,
    ) -> Result<()> {
        for (tag, word_map) in morph_rules {
            for (word, raw_attrs) in word_map {
                let pattern = vec![
                    TokenPattern::new()
                        .with_orth(word.as_str())
                        .with_tag(tag.as_str()),
                ];
                let attrs = split_tag_or_morph_attrs(&self.vocab, raw_attrs)?;
                self.add(vec![pattern], attrs, 0)?;
            }
        }
        Ok(())
    }

    /// Match all rules against `doc` (with `allow_missing = true`), sorted by rule ordinal ascending
    /// so later rules take precedence over earlier rules.
    pub fn predict(&self, doc: &Doc) -> Result<Vec<(usize, Match)>> {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let raw_matches = self
            .matcher
            .call_with_options(doc, &MatchOptions::new().with_allow_missing(true))?;
        let mut ordered: Vec<(usize, Match)> = Vec::with_capacity(raw_matches.len());
        for m in raw_matches {
            if let Some(&rule_idx) = self.key_to_rule.get(&m.match_id) {
                ordered.push((rule_idx, m));
            }
        }
        ordered.sort_by_key(|(rule_idx, m)| (*rule_idx, m.start, m.end, m.match_id));
        Ok(ordered)
    }

    /// Apply matched rules to `doc` in order, raising `E1001` when a rule's `index` falls outside
    /// the matched span bounds.
    pub fn set_annotations(&self, doc: &mut Doc, matches: &[(usize, Match)]) -> Result<()> {
        for &(rule_idx, m) in matches {
            let rule = self.rules.get(rule_idx).ok_or_else(|| {
                SpacyError::Internal(format!(
                    "AttributeRuler rule index {rule_idx} out of bounds"
                ))
            })?;
            let span_len = m.end.saturating_sub(m.start);
            let rel_idx = resolve_span_index(span_len, rule.index).ok_or_else(|| {
                let span_texts: Vec<&str> = (m.start..m.end)
                    .filter_map(|i| doc.get(i).map(|t| t.text()))
                    .collect();
                SpacyError::domain(
                    "E1001",
                    format!(
                        "Target token outside of matched span for match with tokens '{span_texts:?}' and offset '{}'.",
                        rule.index
                    ),
                )
            })?;

            let target_idx = m.start + rel_idx;
            let mut tok = doc.token_mut(target_idx).ok_or_else(|| {
                SpacyError::domain(
                    "E1001",
                    format!("Target token index {target_idx} out of bounds."),
                )
            })?;

            for (&attr, val) in &rule.attrs {
                apply_token_mut_attr(&mut tok, attr, val)?;
            }
            for (ext_key, ext_val) in &rule.ext_attrs {
                tok.ext_mut().set(ext_key, ext_val.clone())?;
            }
        }
        Ok(())
    }

    fn rules_to_wire(&self) -> Vec<AttributeRulerRuleWire> {
        self.rules
            .iter()
            .map(|rule| {
                let mut wire_attrs: BTreeMap<String, ExtValue> = BTreeMap::new();
                for (&attr, val) in &rule.attrs {
                    wire_attrs.insert(attr.as_str().to_string(), token_attr_value_to_ext(val));
                }
                if !rule.ext_attrs.is_empty() {
                    wire_attrs.insert(String::from("_"), ExtValue::Map(rule.ext_attrs.clone()));
                }
                AttributeRulerRuleWire {
                    patterns: rule
                        .patterns
                        .iter()
                        .map(|pat| token_patterns_to_ext_value(pat))
                        .collect(),
                    attrs: wire_attrs,
                    index: rule.index,
                }
            })
            .collect()
    }
}

fn resolve_span_index(span_len: usize, index: isize) -> Option<usize> {
    if span_len == 0 {
        return None;
    }
    if index >= 0 {
        let u = index as usize;
        if u < span_len { Some(u) } else { None }
    } else {
        let neg = index.checked_neg()? as usize;
        if neg <= span_len {
            Some(span_len - neg)
        } else {
            None
        }
    }
}

fn apply_token_mut_attr(
    tok: &mut spacy_core::tokens::TokenMut<'_>,
    attr: AttrId,
    val: &TokenAttrValue,
) -> Result<()> {
    match attr {
        AttrId::Pos => match val {
            TokenAttrValue::Pos(p) => {
                tok.set_pos(*p);
                Ok(())
            }
            TokenAttrValue::Text(s) => tok.set_pos_str(s),
            TokenAttrValue::Id(id) => {
                let parsed = Pos::from_u64(*id).ok_or_else(|| {
                    SpacyError::InvalidInput(format!("unknown universal POS id '{id}'"))
                })?;
                tok.set_pos(parsed);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid POS value in AttributeRuler",
            ))),
        },
        AttrId::Tag => match val {
            TokenAttrValue::Text(s) => tok.set_tag_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_tag(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid TAG value in AttributeRuler",
            ))),
        },
        AttrId::Lemma => match val {
            TokenAttrValue::Text(s) => tok.set_lemma_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_lemma(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid LEMMA value in AttributeRuler",
            ))),
        },
        AttrId::Dep => match val {
            TokenAttrValue::Text(s) => tok.set_dep_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_dep(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid DEP value in AttributeRuler",
            ))),
        },
        AttrId::Morph => match val {
            TokenAttrValue::Morph(s) | TokenAttrValue::Text(s) => tok.set_morph_str(s),
            TokenAttrValue::Id(id) => tok.set_morph(*id),
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid MORPH value in AttributeRuler",
            ))),
        },
        AttrId::Norm => match val {
            TokenAttrValue::Text(s) => tok.set_norm_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_norm(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid NORM value in AttributeRuler",
            ))),
        },
        AttrId::SentStart => match val {
            TokenAttrValue::Bool(b) => tok.set_sent_start(Some(*b)),
            TokenAttrValue::Int(0) => tok.set_sent_start(None),
            TokenAttrValue::Int(1) => tok.set_sent_start(Some(true)),
            TokenAttrValue::Int(-1) => tok.set_sent_start(Some(false)),
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid SENT_START value in AttributeRuler",
            ))),
        },
        AttrId::EntIob => match val {
            TokenAttrValue::Text(s) => {
                let code = validate_ent_iob_str(s)?;
                tok.set_ent_iob(code)
            }
            TokenAttrValue::Int(v) => {
                let code = validate_ent_iob_int(*v)?;
                tok.set_ent_iob(code)
            }
            TokenAttrValue::Id(v) => {
                let code = i64::try_from(*v)
                    .map_err(|_| {
                        SpacyError::domain(
                            "E1025",
                            format!("Invalid ENT_IOB value '{v}'. Expected 0..=3."),
                        )
                    })
                    .and_then(validate_ent_iob_int)?;
                tok.set_ent_iob(code)
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid ENT_IOB value in AttributeRuler",
            ))),
        },
        AttrId::EntType => match val {
            TokenAttrValue::Text(s) => tok.set_ent_type_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_ent_type(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid ENT_TYPE value in AttributeRuler",
            ))),
        },
        AttrId::EntId => match val {
            TokenAttrValue::Text(s) => tok.set_ent_id_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_ent_id(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid ENT_ID value in AttributeRuler",
            ))),
        },
        AttrId::EntKbId => match val {
            TokenAttrValue::Text(s) => tok.set_ent_kb_id_str(s),
            TokenAttrValue::Id(id) => {
                tok.set_ent_kb_id(*id);
                Ok(())
            }
            _ => Err(SpacyError::InvalidInput(String::from(
                "invalid ENT_KB_ID value in AttributeRuler",
            ))),
        },
        _ => Err(SpacyError::InvalidInput(format!(
            "unsupported AttributeRuler target attribute '{}'",
            attr.as_str()
        ))),
    }
}

impl Pipe for AttributeRuler {
    fn name(&self) -> &str {
        &self.name
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        let matches = self.predict(doc)?;
        self.set_annotations(doc, &matches)
    }

    fn is_trainable(&self) -> bool {
        false
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert("validate", ConfigValue::Bool(self.validate));
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let wire = self.rules_to_wire();
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert("vocab", Box::new(|| self.vocab.to_bytes(exclude)));
        getters.insert("patterns", Box::new(move || msgpack_dumps(&wire)));
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
        if !is_excluded("vocab", exclude)
            && let Some(raw_vocab) = bundle.get("vocab")
        {
            self.vocab.from_bytes(raw_vocab, exclude)?;
        }
        if !is_excluded("patterns", exclude)
            && let Some(raw_patterns) = bundle.get("patterns")
        {
            self.clear();
            let wire: Vec<AttributeRulerRuleWire> = msgpack_loads(raw_patterns)?;
            self.add_wire_rules(&wire)?;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }
        if !is_excluded("vocab", exclude) {
            self.vocab.to_disk(dir.join("vocab"), exclude)?;
        }
        if !is_excluded("patterns", exclude) {
            let wire = self.rules_to_wire();
            let raw = msgpack_dumps(&wire)?;
            fs::write(dir.join("patterns"), raw)?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        if !is_excluded("vocab", exclude) {
            let vocab_dir = dir.join("vocab");
            if vocab_dir.exists() {
                self.vocab.from_disk(&vocab_dir, exclude)?;
            }
        }
        if !is_excluded("patterns", exclude) {
            let pat_file = dir.join("patterns");
            let raw = fs::read(&pat_file)?;
            self.clear();
            let wire: Vec<AttributeRulerRuleWire> = msgpack_loads(&raw)?;
            self.add_wire_rules(&wire)?;
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Build the canonical [`FactoryMeta`] for `"attribute_ruler"`.
#[must_use]
pub fn attribute_ruler_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("validate", ConfigValue::Bool(false));
    FactoryMeta::new("attribute_ruler").with_default_config(default_cfg)
}

/// Register the `"attribute_ruler"` factory in `registry`.
pub fn register_attribute_ruler_factory(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("attribute_ruler", attribute_ruler_factory_meta(), |ctx| {
        let validate = match ctx.pipe_cfg().get("validate") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for attribute_ruler.validate, found {other:?}"
                )));
            }
        };
        Ok(Box::new(AttributeRuler::with_options(
            Arc::clone(ctx.vocab()),
            ctx.name(),
            validate,
        )))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_core::tokens::{ExtensionSpec, Token};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn attribute_ruler_updates_attrs_extensions_tag_map_morph_rules_and_validates() {
        assert_send_sync::<AttributeRuler>();

        let vocab = Arc::new(Vocab::new());
        Token::set_extension(
            &vocab,
            "rule_hit",
            ExtensionSpec::default_value(ExtValue::Bool(false)),
            false,
        )
        .unwrap();

        let mut ruler = AttributeRuler::new(Arc::clone(&vocab), "attribute_ruler");
        assert!(ruler.is_serializable());
        assert!(!ruler.is_trainable());

        // Multi-token rule with negative index (-1) updating POS, MORPH, LEMMA, and custom extension.
        let mut attrs = BTreeMap::new();
        attrs.insert(AttrId::Pos, TokenAttrValue::Pos(Pos::Propn));
        attrs.insert(AttrId::Lemma, TokenAttrValue::Text(String::from("NewYork")));
        attrs.insert(
            AttrId::Morph,
            TokenAttrValue::Morph(String::from("Number=Sing")),
        );
        let mut exts = BTreeMap::new();
        exts.insert(String::from("rule_hit"), ExtValue::Bool(true));

        ruler
            .add_rule(
                AttributeRulerRule::new(
                    vec![vec![
                        TokenPattern::new().with_orth("New"),
                        TokenPattern::new().with_orth("York"),
                    ]],
                    attrs,
                    -1,
                )
                .with_ext_attrs(exts),
            )
            .unwrap();

        // Tag map and morph rules.
        let mut tag_map = BTreeMap::new();
        let mut nn_entry = BTreeMap::new();
        nn_entry.insert(String::from("POS"), String::from("NOUN"));
        nn_entry.insert(String::from("Number"), String::from("Sing"));
        tag_map.insert(String::from("NN"), nn_entry);
        ruler.load_from_tag_map(&tag_map).unwrap();

        let mut morph_rules = BTreeMap::new();
        let mut vbd_map = BTreeMap::new();
        let mut went_map = BTreeMap::new();
        went_map.insert(String::from("LEMMA"), String::from("go"));
        went_map.insert(String::from("Tense"), String::from("Past"));
        vbd_map.insert(String::from("went"), went_map);
        morph_rules.insert(String::from("VBD"), vbd_map);
        ruler.load_from_morph_rules(&morph_rules).unwrap();

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["cat", "went", "to", "New", "York"],
            None,
        )
        .unwrap();
        doc.token_mut(0).unwrap().set_tag_str("NN").unwrap();
        doc.token_mut(1).unwrap().set_tag_str("VBD").unwrap();

        ruler.call(&mut doc).unwrap();
        assert_eq!(doc.get(0).unwrap().pos(), Pos::Noun);
        assert_eq!(
            doc.get(0).unwrap().morph().unwrap().to_string(),
            "Number=Sing"
        );
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "go");
        assert_eq!(
            doc.get(1).unwrap().morph().unwrap().to_string(),
            "Tense=Past"
        );
        assert_eq!(doc.get(4).unwrap().pos(), Pos::Propn);
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "NewYork");
        assert_eq!(
            doc.get(4).unwrap().ext().get("rule_hit").unwrap(),
            ExtValue::Bool(true)
        );

        // Reject ORTH/TEXT, invalid ENT_IOB (E1025), and out-of-bounds index (E1001).
        assert!(matches!(
            ruler.add_patterns_from_json(
                r#"[{"patterns":[[{"ORTH":"x"}]],"attrs":{"ORTH":"y"},"index":0}]"#
            ),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            ruler.add_patterns_from_json(
                r#"[{"patterns":[[{"ORTH":"x"}]],"attrs":{"TEXT":"y"},"index":0}]"#
            ),
            Err(SpacyError::InvalidInput(_))
        ));
        let mut bad_iob = BTreeMap::new();
        bad_iob.insert(AttrId::EntIob, TokenAttrValue::Text(String::from("Z")));
        assert_eq!(
            ruler
                .add(vec![vec![TokenPattern::new().with_orth("x")]], bad_iob, 0)
                .unwrap_err()
                .code(),
            Some("E1025")
        );

        let mut oob_ruler = AttributeRuler::new(Arc::clone(&vocab), "attribute_ruler");
        let mut pos_attr = BTreeMap::new();
        pos_attr.insert(AttrId::Pos, TokenAttrValue::Pos(Pos::Noun));
        oob_ruler
            .add(
                vec![vec![TokenPattern::new().with_orth("cat")]],
                pos_attr,
                5,
            )
            .unwrap();
        assert_eq!(oob_ruler.call(&mut doc).unwrap_err().code(), Some("E1001"));

        // Bytes & disk roundtrip.
        let bytes = ruler.to_bytes(&["vocab"]).unwrap();
        let mut restored = AttributeRuler::new(Arc::clone(&vocab), "attribute_ruler");
        restored.from_bytes(&bytes, &["vocab"]).unwrap();
        assert_eq!(restored.len(), ruler.len());

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("spacy_rules_ar_{}_{id}", std::process::id()));
        ruler.to_disk(&dir, &["vocab"]).unwrap();
        let mut from_disk = AttributeRuler::new(Arc::clone(&vocab), "attribute_ruler");
        from_disk.from_disk(&dir, &["vocab"]).unwrap();
        assert_eq!(from_disk.len(), ruler.len());
        let _ = fs::remove_dir_all(&dir);
    }
}
