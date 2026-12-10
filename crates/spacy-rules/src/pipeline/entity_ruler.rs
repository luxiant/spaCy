//! Rule-based named entity recognizer (`EntityRuler`) matching `spacy/pipeline/entityruler.py` (`DQ-101`, `DQ-102`).

use std::any::Any;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, ExtValue, SetEntsDefault, SpanRecord};
use spacy_core::typedefs::HashId;
use spacy_core::util::ensure_path;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{
    json_loads, msgpack_dumps, msgpack_loads, read_json, read_jsonl, write_json, write_jsonl,
};
use spacy_language::defaults::LanguageDefaults;
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};
use spacy_language::tokenizer::Tokenizer;

use crate::diag::emit_warning;
use crate::lang::builtin_language_spec;
use crate::matcher::{
    Match, Matcher, PhraseMatcher, TokenPattern, parse_token_patterns_from_ext_value,
    token_patterns_to_ext_value,
};

// DD:DQ-101 — Separate &mut self pattern mutation from &self Send + Sync inference with typed + JSONL(.gz) I/O and no external types.
// DD:DQ-102 — Implement EntityRuler with Matcher + PhraseMatcher, ent_id_sep, overlap resolution, overwrite policy, and exclude serialization.

/// Default separator joining entity labels and entity IDs (`"||"`).
pub const DEFAULT_ENT_ID_SEP: &str = "||";

/// Pattern payload accepted by [`EntityRuler`] and [`crate::pipeline::SpanRuler`].
#[derive(Debug, Clone, PartialEq)]
pub enum RulerPattern {
    /// Exact phrase string tokenized into a [`Doc`] for `PhraseMatcher`.
    Phrase(String),
    /// Token-level pattern list evaluated by `Matcher`.
    Token(Vec<TokenPattern>),
}

/// Single rule entry for [`EntityRuler`].
#[derive(Debug, Clone, PartialEq)]
pub struct EntityRulerPattern {
    /// Entity type label (e.g. `"ORG"`, `"GPE"`).
    pub label: String,
    /// Phrase or token-level match specification.
    pub pattern: RulerPattern,
    /// Optional entity identifier stored on matched tokens as `ent_id`.
    pub id: Option<String>,
}

impl EntityRulerPattern {
    /// Create a phrase pattern entry.
    #[must_use]
    pub fn phrase(label: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            pattern: RulerPattern::Phrase(text.into()),
            id: None,
        }
    }

    /// Create a token-pattern entry.
    #[must_use]
    pub fn token(label: impl Into<String>, pattern: Vec<TokenPattern>) -> Self {
        Self {
            label: label.into(),
            pattern: RulerPattern::Token(pattern),
            id: None,
        }
    }

    /// Attach an optional entity identifier to this pattern entry.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
}

/// Configuration options for [`EntityRuler`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityRulerOptions {
    /// Token attribute matched by the internal [`PhraseMatcher`] (default [`AttrId::Orth`]).
    pub phrase_matcher_attr: AttrId,
    /// Validate token patterns against strict spaCy schema rules (default `false`).
    pub validate: bool,
    /// Overwrite pre-existing overlapping entities in `doc.ents()` (default `false`).
    pub overwrite: bool,
    /// Internal separator between label and entity ID (default `"||"`).
    pub ent_id_sep: String,
}

impl Default for EntityRulerOptions {
    fn default() -> Self {
        Self {
            phrase_matcher_attr: AttrId::Orth,
            validate: false,
            overwrite: false,
            ent_id_sep: String::from(DEFAULT_ENT_ID_SEP),
        }
    }
}

impl EntityRulerOptions {
    /// Create default [`EntityRulerOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EntityRulerCfgWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    overwrite: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ent_id_sep: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phrase_matcher_attr: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EntityRulerBytesWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    overwrite: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ent_id_sep: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    phrase_matcher_attr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    patterns: Option<Vec<ExtValue>>,
}

pub(crate) fn default_tokenizer_for_lang(lang: &str, vocab: Arc<Vocab>) -> Result<Tokenizer> {
    let defaults = if !lang.is_empty() {
        match builtin_language_spec(lang) {
            Ok(spec) => spec.defaults(),
            Err(_) => LanguageDefaults::base(),
        }
    } else {
        LanguageDefaults::base()
    };
    defaults.create_tokenizer(vocab)
}

pub(crate) fn parse_ruler_pattern_ext(
    val: &ExtValue,
    validate: bool,
) -> Result<(String, RulerPattern, Option<String>)> {
    let ExtValue::Map(map) = val else {
        return Err(SpacyError::domain(
            "E097",
            format!(
                "Invalid pattern: expected object with 'label' and 'pattern' keys, got {val:?}"
            ),
        ));
    };
    let label = match map.get("label") {
        Some(ExtValue::String(s)) if !s.is_empty() => s.clone(),
        other => {
            return Err(SpacyError::domain(
                "E097",
                format!("Invalid pattern: expected non-empty string 'label', got {other:?}"),
            ));
        }
    };
    let id = match map.get("id") {
        None | Some(ExtValue::Null) => None,
        Some(ExtValue::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(SpacyError::domain(
                "E097",
                format!("Invalid pattern: expected string 'id', got {other:?}"),
            ));
        }
    };
    let pattern = match map.get("pattern") {
        Some(ExtValue::String(phrase)) => RulerPattern::Phrase(phrase.clone()),
        Some(arr @ ExtValue::Array(_)) => {
            let parsed = parse_token_patterns_from_ext_value(arr, validate)?;
            RulerPattern::Token(parsed)
        }
        other => {
            return Err(SpacyError::domain(
                "E097",
                format!(
                    "Invalid pattern: expected token pattern (list of dicts) or phrase pattern (string) but got: {other:?}"
                ),
            ));
        }
    };
    Ok((label, pattern, id))
}

pub(crate) fn ruler_pattern_to_ext(
    label: &str,
    pattern: &RulerPattern,
    id: Option<&str>,
) -> ExtValue {
    let mut map = BTreeMap::new();
    map.insert(String::from("label"), ExtValue::String(label.to_string()));
    let pat_val = match pattern {
        RulerPattern::Phrase(s) => ExtValue::String(s.clone()),
        RulerPattern::Token(tokens) => token_patterns_to_ext_value(tokens),
    };
    map.insert(String::from("pattern"), pat_val);
    if let Some(ent_id) = id {
        map.insert(String::from("id"), ExtValue::String(ent_id.to_string()));
    }
    ExtValue::Map(map)
}

fn is_jsonl_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".jsonl") || lower.ends_with(".jsonl.gz")
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

pub(crate) fn parse_phrase_attr_config(val: Option<&ConfigValue>) -> Result<AttrId> {
    match val {
        None | Some(ConfigValue::Null) => Ok(AttrId::Orth),
        Some(ConfigValue::String(s)) => AttrId::from_name(s)
            .ok_or_else(|| SpacyError::InvalidInput(format!("unknown phrase_matcher_attr '{s}'"))),
        Some(ConfigValue::Int(id)) => {
            let raw = u64::try_from(*id).map_err(|_| {
                SpacyError::InvalidInput(format!("invalid negative phrase_matcher_attr id '{id}'"))
            })?;
            AttrId::from_u64(raw).ok_or_else(|| {
                SpacyError::InvalidInput(format!("unknown phrase_matcher_attr id '{raw}'"))
            })
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected string, int, or null for phrase_matcher_attr, found {other:?}"
        ))),
    }
}

/// Rule-based named entity recognition pipeline component combining [`Matcher`] and [`PhraseMatcher`].
#[derive(Debug)]
pub struct EntityRuler {
    vocab: Arc<Vocab>,
    tokenizer: Tokenizer,
    name: String,
    matcher: Matcher,
    phrase_matcher: PhraseMatcher,
    patterns: Vec<EntityRulerPattern>,
    ent_id_map: BTreeMap<HashId, (String, String)>,
    phrase_matcher_attr: AttrId,
    validate: bool,
    overwrite: bool,
    ent_id_sep: String,
}

impl EntityRuler {
    /// Construct an [`EntityRuler`] with default options and an internal [`Tokenizer`]
    /// derived from `vocab.lang()`.
    pub fn new(vocab: Arc<Vocab>, name: impl Into<String>) -> Result<Self> {
        Self::with_options(vocab, name, EntityRulerOptions::default())
    }

    /// Construct an [`EntityRuler`] with explicit [`EntityRulerOptions`].
    pub fn with_options(
        vocab: Arc<Vocab>,
        name: impl Into<String>,
        options: EntityRulerOptions,
    ) -> Result<Self> {
        let lang = vocab.lang().to_string();
        let tokenizer = default_tokenizer_for_lang(&lang, Arc::clone(&vocab))?;
        Self::with_options_and_tokenizer(vocab, tokenizer, name, options)
    }

    /// Construct an [`EntityRuler`] with an explicit [`Tokenizer`] for phrase pattern tokenization.
    pub fn with_options_and_tokenizer(
        vocab: Arc<Vocab>,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        options: EntityRulerOptions,
    ) -> Result<Self> {
        let matcher = Matcher::with_validate(Arc::clone(&vocab), options.validate);
        let phrase_matcher = PhraseMatcher::with_options(
            Arc::clone(&vocab),
            options.phrase_matcher_attr,
            options.validate,
        )?;
        Ok(Self {
            vocab,
            tokenizer,
            name: name.into(),
            matcher,
            phrase_matcher,
            patterns: Vec::new(),
            ent_id_map: BTreeMap::new(),
            phrase_matcher_attr: options.phrase_matcher_attr,
            validate: options.validate,
            overwrite: options.overwrite,
            ent_id_sep: options.ent_id_sep,
        })
    }

    /// Replace the internal [`Tokenizer`] used to tokenize [`RulerPattern::Phrase`] entries.
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: Tokenizer) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Update the internal [`Tokenizer`] in place.
    pub fn set_tokenizer(&mut self, tokenizer: Tokenizer) {
        self.tokenizer = tokenizer;
    }

    /// Return the configured `overwrite` policy.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Update the `overwrite` policy.
    pub fn set_overwrite(&mut self, overwrite: bool) {
        self.overwrite = overwrite;
    }

    /// Return the configured `ent_id_sep` separator.
    #[must_use]
    pub fn ent_id_sep(&self) -> &str {
        &self.ent_id_sep
    }

    /// Return the configured [`PhraseMatcher`] attribute.
    #[must_use]
    pub const fn phrase_matcher_attr(&self) -> AttrId {
        self.phrase_matcher_attr
    }

    /// Return whether strict pattern validation is enabled.
    #[must_use]
    pub const fn validate(&self) -> bool {
        self.validate
    }

    /// Return all registered patterns in insertion order.
    #[must_use]
    pub fn patterns(&self) -> &[EntityRulerPattern] {
        &self.patterns
    }

    /// Return the number of registered patterns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// Return `true` if no patterns are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Return all distinct entity labels in deterministic ascending order.
    #[must_use]
    pub fn labels(&self) -> Vec<String> {
        let unique: BTreeSet<&str> = self.patterns.iter().map(|p| p.label.as_str()).collect();
        unique.into_iter().map(String::from).collect()
    }

    /// Return all distinct entity IDs in deterministic ascending order.
    #[must_use]
    pub fn ent_ids(&self) -> Vec<String> {
        let unique: BTreeSet<&str> = self
            .patterns
            .iter()
            .filter_map(|p| p.id.as_deref())
            .collect();
        unique.into_iter().map(String::from).collect()
    }

    fn create_combined_label(&self, label: &str, id: Option<&str>) -> String {
        match id {
            Some(ent_id) => format!("{label}{}{ent_id}", self.ent_id_sep),
            None => label.to_string(),
        }
    }

    fn register_single_pattern(&mut self, entry: &EntityRulerPattern) -> Result<()> {
        let combined = self.create_combined_label(&entry.label, entry.id.as_deref());
        let match_id = match &entry.pattern {
            RulerPattern::Phrase(text) => {
                let doc = self.tokenizer.tokenize(text)?;
                self.phrase_matcher.add(&combined, &[&doc])?
            }
            RulerPattern::Token(tokens) => self.matcher.add(&combined, vec![tokens.clone()])?,
        };
        if let Some(ent_id) = &entry.id {
            self.ent_id_map
                .insert(match_id, (entry.label.clone(), ent_id.clone()));
        }
        Ok(())
    }

    /// Add one or more [`EntityRulerPattern`] entries to this ruler.
    pub fn add_patterns(&mut self, patterns: Vec<EntityRulerPattern>) -> Result<()> {
        for entry in patterns {
            self.register_single_pattern(&entry)?;
            self.patterns.push(entry);
        }
        Ok(())
    }

    /// Add pre-tokenized or pre-annotated phrase [`Doc`] patterns directly to the internal [`PhraseMatcher`].
    pub fn add_phrase_docs(
        &mut self,
        label: impl Into<String>,
        docs: &[&Doc],
        id: Option<String>,
    ) -> Result<()> {
        let label = label.into();
        let combined = self.create_combined_label(&label, id.as_deref());
        let match_id = self.phrase_matcher.add(&combined, docs)?;
        if let Some(ent_id) = &id {
            self.ent_id_map
                .insert(match_id, (label.clone(), ent_id.clone()));
        }
        for doc in docs {
            self.patterns.push(EntityRulerPattern {
                label: label.clone(),
                pattern: RulerPattern::Phrase(doc.text().to_string()),
                id: id.clone(),
            });
        }
        Ok(())
    }

    /// Parse and add patterns from a JSON string (accepts a JSON array of pattern objects).
    pub fn add_patterns_from_json(&mut self, json_str: &str) -> Result<()> {
        let parsed: ExtValue = json_loads(json_str)?;
        let ExtValue::Array(items) = parsed else {
            return Err(SpacyError::domain(
                "E097",
                "Invalid patterns JSON: expected an array of pattern objects.",
            ));
        };
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            let (label, pattern, id) = parse_ruler_pattern_ext(item, self.validate)?;
            out.push(EntityRulerPattern { label, pattern, id });
        }
        self.add_patterns(out)
    }

    /// Remove all patterns associated with `ent_id`, returning `E1024` if no pattern matches.
    pub fn remove(&mut self, ent_id: &str) -> Result<()> {
        let orig_len = self.patterns.len();
        let remaining: Vec<EntityRulerPattern> = self
            .patterns
            .iter()
            .filter(|p| p.id.as_deref() != Some(ent_id))
            .cloned()
            .collect();
        if remaining.len() == orig_len {
            return Err(SpacyError::domain(
                "E1024",
                format!(
                    "A pattern with ID '{ent_id}' is not present in '{}' patterns.",
                    self.name
                ),
            ));
        }
        self.clear()?;
        self.add_patterns(remaining)
    }

    /// Remove all registered patterns and reset the internal matchers.
    pub fn clear(&mut self) -> Result<()> {
        self.patterns.clear();
        self.ent_id_map.clear();
        self.matcher = Matcher::with_validate(Arc::clone(&self.vocab), self.validate);
        self.phrase_matcher = PhraseMatcher::with_options(
            Arc::clone(&self.vocab),
            self.phrase_matcher_attr,
            self.validate,
        )?;
        Ok(())
    }

    /// Collect deduplicated, length-prioritized entity candidate matches without mutating `doc`.
    pub fn predict(&self, doc: &Doc) -> Result<Vec<Match>> {
        if self.is_empty() {
            emit_warning(
                "W036",
                &format!(
                    "The component '{}' does not have any patterns defined.",
                    self.name
                ),
            );
            return Ok(Vec::new());
        }

        let mut combined: BTreeSet<Match> = BTreeSet::new();
        if !self.matcher.is_empty() {
            for m in self.matcher.call(doc)? {
                if m.start < m.end {
                    combined.insert(m);
                }
            }
        }
        if !self.phrase_matcher.is_empty() {
            for m in self.phrase_matcher.call(doc)? {
                if m.start < m.end {
                    combined.insert(m);
                }
            }
        }

        let mut matches: Vec<Match> = combined.into_iter().collect();
        matches.sort_by_key(|m| (Reverse(m.end - m.start), m.start, m.match_id));
        Ok(matches)
    }

    /// Apply candidate matches to `doc.ents()` respecting `overwrite` and non-overlapping constraints.
    pub fn set_annotations(&self, doc: &mut Doc, matches: &[Match]) -> Result<()> {
        let mut entities: Vec<SpanRecord> = doc
            .ents()
            .into_iter()
            .map(|s| SpanRecord {
                start: s.start(),
                end: s.end(),
                label: s.label(),
                kb_id: s.kb_id(),
                id: s.id(),
            })
            .collect();
        let mut new_entities: Vec<SpanRecord> = Vec::new();
        let mut seen = vec![false; doc.len()];

        for m in matches {
            if m.start >= m.end || m.end > doc.len() {
                continue;
            }
            if !self.overwrite {
                let has_existing_ent =
                    (m.start..m.end).any(|idx| doc.get(idx).is_some_and(|tok| tok.ent_type() != 0));
                if has_existing_ent {
                    continue;
                }
            }
            if seen[m.start..m.end].iter().any(|&used| used) {
                continue;
            }

            let (label_id, ent_id_hash) = match self.ent_id_map.get(&m.match_id) {
                Some((ent_label, ent_id)) => {
                    let lbl = doc.vocab().strings().add(ent_label)?;
                    let eid = doc.vocab().strings().add(ent_id)?;
                    (lbl, eid)
                }
                None => (m.match_id, 0),
            };
            new_entities.push(SpanRecord {
                start: m.start,
                end: m.end,
                label: label_id,
                kb_id: 0,
                id: ent_id_hash,
            });
            entities.retain(|e| !(e.start < m.end && e.end > m.start));
            for slot in &mut seen[m.start..m.end] {
                *slot = true;
            }
        }

        entities.extend(new_entities);
        entities.sort_by_key(|e| (e.start, e.end));
        doc.set_ents(&entities, SetEntsDefault::Outside)
    }

    fn patterns_as_ext(&self) -> Vec<ExtValue> {
        self.patterns
            .iter()
            .map(|p| ruler_pattern_to_ext(&p.label, &p.pattern, p.id.as_deref()))
            .collect()
    }

    fn load_patterns_from_ext_list(&mut self, items: &[ExtValue]) -> Result<()> {
        let mut parsed = Vec::with_capacity(items.len());
        for item in items {
            let (label, pattern, id) = parse_ruler_pattern_ext(item, self.validate)?;
            parsed.push(EntityRulerPattern { label, pattern, id });
        }
        self.add_patterns(parsed)
    }

    fn load_jsonl_file(&mut self, path: &Path) -> Result<()> {
        let mut items = Vec::new();
        for row_res in read_jsonl::<ExtValue>(path)? {
            items.push(row_res?);
        }
        self.load_patterns_from_ext_list(&items)
    }
}

impl Pipe for EntityRuler {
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

    fn labels(&self) -> Vec<String> {
        EntityRuler::labels(self)
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert(
            "phrase_matcher_attr",
            if self.phrase_matcher_attr == AttrId::Orth {
                ConfigValue::Null
            } else {
                ConfigValue::String(self.phrase_matcher_attr.as_str().to_string())
            },
        );
        sec.insert("validate", ConfigValue::Bool(self.validate));
        sec.insert("overwrite_ents", ConfigValue::Bool(self.overwrite));
        sec.insert("ent_id_sep", ConfigValue::String(self.ent_id_sep.clone()));
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let wire = EntityRulerBytesWire {
            overwrite: if is_excluded("overwrite", exclude) || is_excluded("cfg", exclude) {
                None
            } else {
                Some(self.overwrite)
            },
            ent_id_sep: if is_excluded("ent_id_sep", exclude) || is_excluded("cfg", exclude) {
                None
            } else {
                Some(self.ent_id_sep.clone())
            },
            phrase_matcher_attr: if is_excluded("phrase_matcher_attr", exclude)
                || is_excluded("cfg", exclude)
            {
                None
            } else {
                Some(self.phrase_matcher_attr.as_str().to_string())
            },
            patterns: if is_excluded("patterns", exclude) {
                None
            } else {
                Some(self.patterns_as_ext())
            },
        };
        msgpack_dumps(&wire)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let wire: EntityRulerBytesWire = msgpack_loads(bytes)?;
        if !is_excluded("overwrite", exclude)
            && !is_excluded("cfg", exclude)
            && let Some(ov) = wire.overwrite
        {
            self.overwrite = ov;
        }
        if !is_excluded("ent_id_sep", exclude)
            && !is_excluded("cfg", exclude)
            && let Some(sep) = wire.ent_id_sep
        {
            self.ent_id_sep = sep;
        }
        if !is_excluded("phrase_matcher_attr", exclude)
            && !is_excluded("cfg", exclude)
            && let Some(attr_name) = wire.phrase_matcher_attr
        {
            self.phrase_matcher_attr =
                AttrId::from_name(&attr_name).ok_or_else(|| SpacyError::Serialization {
                    format: "msgpack",
                    message: format!("unknown phrase_matcher_attr '{attr_name}'"),
                })?;
        }
        if !is_excluded("patterns", exclude) {
            self.clear()?;
            if let Some(items) = wire.patterns {
                self.load_patterns_from_ext_list(&items)?;
            }
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let dest = ensure_path(path);
        if is_jsonl_path(&dest) {
            if let Some(parent) = dest.parent()
                && !parent.as_os_str().is_empty()
                && !parent.exists()
            {
                fs::create_dir_all(parent)?;
            }
            return write_jsonl(&dest, self.patterns_as_ext().iter());
        }

        if !dest.exists() {
            fs::create_dir_all(&dest)?;
        }
        if !is_excluded("cfg", exclude) {
            let cfg_wire = EntityRulerCfgWire {
                overwrite: Some(self.overwrite),
                ent_id_sep: Some(self.ent_id_sep.clone()),
                phrase_matcher_attr: Some(self.phrase_matcher_attr.as_str().to_string()),
            };
            write_json(dest.join("cfg"), &cfg_wire)?;
        }
        if !is_excluded("patterns", exclude) {
            write_jsonl(dest.join("patterns.jsonl"), self.patterns_as_ext().iter())?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let src = ensure_path(path);
        if is_jsonl_path(&src) {
            if !src.is_file() {
                return Err(SpacyError::domain(
                    "E1023",
                    format!(
                        "Couldn't read EntityRuler from the {}. This file doesn't exist.",
                        src.display()
                    ),
                ));
            }
            self.clear()?;
            return self.load_jsonl_file(&src);
        }

        let depr_jsonl = src.with_extension("jsonl");
        if depr_jsonl.is_file() && !src.is_dir() {
            self.clear()?;
            return self.load_jsonl_file(&depr_jsonl);
        }

        if !src.is_dir() {
            return Err(SpacyError::domain(
                "E146",
                format!("Could not access {}.", src.display()),
            ));
        }

        if !is_excluded("cfg", exclude) {
            let cfg_path = src.join("cfg");
            if cfg_path.is_file() {
                let cfg_wire: EntityRulerCfgWire = read_json(&cfg_path)?;
                if let Some(ov) = cfg_wire.overwrite {
                    self.overwrite = ov;
                }
                if let Some(sep) = cfg_wire.ent_id_sep {
                    self.ent_id_sep = sep;
                }
                if let Some(attr_name) = cfg_wire.phrase_matcher_attr {
                    self.phrase_matcher_attr =
                        AttrId::from_name(&attr_name).ok_or_else(|| SpacyError::Serialization {
                            format: "json",
                            message: format!("unknown phrase_matcher_attr '{attr_name}'"),
                        })?;
                }
            }
        }
        if !is_excluded("patterns", exclude) {
            self.clear()?;
            let pat_path = src.join("patterns.jsonl");
            if pat_path.is_file() {
                self.load_jsonl_file(&pat_path)?;
            }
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

/// Build the canonical [`FactoryMeta`] for `"entity_ruler"`.
#[must_use]
pub fn entity_ruler_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("phrase_matcher_attr", ConfigValue::Null);
    default_cfg.insert("validate", ConfigValue::Bool(false));
    default_cfg.insert("overwrite_ents", ConfigValue::Bool(false));
    default_cfg.insert(
        "ent_id_sep",
        ConfigValue::String(String::from(DEFAULT_ENT_ID_SEP)),
    );

    let mut weights = BTreeMap::new();
    weights.insert(String::from("ents_f"), Some(1.0));
    weights.insert(String::from("ents_p"), Some(0.0));
    weights.insert(String::from("ents_r"), Some(0.0));
    weights.insert(String::from("ents_per_type"), None);

    FactoryMeta::new("entity_ruler")
        .with_assigns(["doc.ents", "token.ent_type", "token.ent_iob"])
        .with_default_config(default_cfg)
        .with_default_score_weights(weights)
}

/// Register the `"entity_ruler"` factory in `registry`.
pub fn register_entity_ruler_factory(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("entity_ruler", entity_ruler_factory_meta(), |ctx| {
        let phrase_matcher_attr =
            parse_phrase_attr_config(ctx.pipe_cfg().get("phrase_matcher_attr"))?;
        let validate = match ctx.pipe_cfg().get("validate") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for entity_ruler.validate, found {other:?}"
                )));
            }
        };
        let overwrite = match ctx.pipe_cfg().get("overwrite_ents") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for entity_ruler.overwrite_ents, found {other:?}"
                )));
            }
        };
        let ent_id_sep = match ctx.pipe_cfg().get("ent_id_sep") {
            None | Some(ConfigValue::Null) => String::from(DEFAULT_ENT_ID_SEP),
            Some(ConfigValue::String(s)) => s.clone(),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string for entity_ruler.ent_id_sep, found {other:?}"
                )));
            }
        };
        let tokenizer = default_tokenizer_for_lang(ctx.lang(), Arc::clone(ctx.vocab()))?;
        let ruler = EntityRuler::with_options_and_tokenizer(
            Arc::clone(ctx.vocab()),
            tokenizer,
            ctx.name(),
            EntityRulerOptions {
                phrase_matcher_attr,
                validate,
                overwrite,
                ent_id_sep,
            },
        )?;
        Ok(Box::new(ruler))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use spacy_core::vocab::VocabOptions;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn entity_ruler_matches_phrases_tokens_ids_overwrite_remove_and_serialization() {
        assert_send_sync::<EntityRuler>();

        let vocab = Arc::new(Vocab::with_options(VocabOptions {
            lang: String::from("en"),
            ..VocabOptions::default()
        }));
        let mut ruler = EntityRuler::new(Arc::clone(&vocab), "entity_ruler").unwrap();
        assert!(ruler.is_serializable());
        assert!(!ruler.is_trainable());

        // Empty ruler emits W036 and returns no matches.
        let mut empty_doc = Doc::from_words(Arc::clone(&vocab), &["Apple"], None).unwrap();
        ruler.call(&mut empty_doc).unwrap();
        assert!(empty_doc.ents().is_empty());

        ruler
            .add_patterns(vec![
                EntityRulerPattern::phrase("ORG", "Apple Inc.").with_id("apple-hq"),
                EntityRulerPattern::token(
                    "GPE",
                    vec![
                        TokenPattern::new().with_lower("new"),
                        TokenPattern::new().with_lower("york"),
                    ],
                )
                .with_id("nyc"),
            ])
            .unwrap();
        assert_eq!(ruler.len(), 2);
        assert_eq!(ruler.labels(), vec!["GPE", "ORG"]);
        assert_eq!(ruler.ent_ids(), vec!["apple-hq", "nyc"]);

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Apple", "Inc.", "opened", "in", "New", "York"],
            None,
        )
        .unwrap();
        ruler.call(&mut doc).unwrap();
        assert_eq!(doc.ents().len(), 2);
        assert_eq!(doc.ents()[0].text(), "Apple Inc.");
        assert_eq!(doc.ents()[0].label_().unwrap().as_ref(), "ORG");
        assert_eq!(doc.get(0).unwrap().ent_id_().unwrap().as_ref(), "apple-hq");
        assert_eq!(doc.ents()[1].text(), "New York");
        assert_eq!(doc.ents()[1].label_().unwrap().as_ref(), "GPE");

        // overwrite = false preserves existing entities; overwrite = true replaces them.
        let custom_lbl = vocab.strings().add("EXISTING").unwrap();
        let mut doc2 =
            Doc::from_words(Arc::clone(&vocab), &["Apple", "Inc.", "today"], None).unwrap();
        doc2.set_ents(
            &[SpanRecord::with_label(0, 1, custom_lbl)],
            SetEntsDefault::Outside,
        )
        .unwrap();
        ruler.call(&mut doc2).unwrap();
        assert_eq!(doc2.ents().len(), 1);
        assert_eq!(doc2.ents()[0].label_().unwrap().as_ref(), "EXISTING");

        ruler.set_overwrite(true);
        ruler.call(&mut doc2).unwrap();
        assert_eq!(doc2.ents().len(), 1);
        assert_eq!(doc2.ents()[0].text(), "Apple Inc.");
        assert_eq!(doc2.ents()[0].label_().unwrap().as_ref(), "ORG");

        // remove & missing ID E1024.
        assert_eq!(ruler.remove("missing").unwrap_err().code(), Some("E1024"));
        ruler.remove("nyc").unwrap();
        assert_eq!(ruler.len(), 1);

        // JSONL.gz and directory round-trip.
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("spacy_rules_er_{}_{id}", std::process::id()));
        ruler.to_disk(&dir, &[]).unwrap();
        let mut from_dir = EntityRuler::new(Arc::clone(&vocab), "entity_ruler").unwrap();
        from_dir.from_disk(&dir, &[]).unwrap();
        assert_eq!(from_dir.len(), 1);
        assert!(from_dir.overwrite());

        let jsonl_gz = dir.join("export.jsonl.gz");
        ruler.to_disk(&jsonl_gz, &[]).unwrap();
        let mut from_gz = EntityRuler::new(Arc::clone(&vocab), "entity_ruler").unwrap();
        from_gz.from_disk(&jsonl_gz, &[]).unwrap();
        assert_eq!(from_gz.len(), 1);

        assert_eq!(
            from_gz
                .from_disk(&dir.join("absent.jsonl"), &[])
                .unwrap_err()
                .code(),
            Some("E1023")
        );

        let bytes = ruler.to_bytes(&[]).unwrap();
        let mut from_bytes = EntityRuler::new(Arc::clone(&vocab), "entity_ruler").unwrap();
        from_bytes.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(from_bytes.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
