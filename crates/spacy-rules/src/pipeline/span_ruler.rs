//! Rule-based span and entity recognizer (`SpanRuler`) matching `spacy/pipeline/span_ruler.py` (`DQ-101`, `DQ-104`).

use std::any::Any;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, ExtValue, SetEntsDefault, SpanGroup, SpanRecord};
use spacy_core::typedefs::HashId;
use spacy_core::util::{BytesGetter, ensure_path, to_bytes_map};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{json_dumps, json_loads, msgpack_loads, read_jsonl, write_jsonl};
use spacy_language::pipeline::{FactoryMeta, FactoryRegistry, Pipe};
use spacy_language::tokenizer::Tokenizer;

use crate::diag::emit_warning;
use crate::matcher::{Matcher, PhraseMatcher};
use crate::pipeline::entity_ruler::{
    RulerPattern, default_tokenizer_for_lang, parse_phrase_attr_config, parse_ruler_pattern_ext,
    ruler_pattern_to_ext,
};

// DD:DQ-101 — Separate &mut self pattern mutation from &self Send + Sync inference with typed + JSONL(.gz) I/O and no external types.
// DD:DQ-104 — Implement SpanRuler targeting SpanGroup and optional Doc::ents with SpanFilterPolicy and Serialization error on Custom filters.

/// Default `Doc::spans` group key used by [`SpanRuler`].
pub const DEFAULT_SPANS_KEY: &str = "ruler";

/// Registered config identifier for [`SpanFilterPolicy::FilterSpans`].
pub const FIRST_LONGEST_SPANS_FILTER: &str = "spacy.first_longest_spans_filter.v1";

/// Registered config identifier for [`SpanFilterPolicy::PrioritizeNewEnts`].
pub const PRIORITIZE_NEW_ENTS_FILTER: &str = "spacy.prioritize_new_ents_filter.v1";

/// Registered config identifier for [`SpanFilterPolicy::PrioritizeExistingEnts`].
pub const PRIORITIZE_EXISTING_ENTS_FILTER: &str = "spacy.prioritize_existing_ents_filter.v1";

/// Single pattern rule for [`SpanRuler`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpanRulerPattern {
    /// Span label (e.g. `"ORG"`, `"SKILL"`).
    pub label: String,
    /// Phrase or token-level match specification.
    pub pattern: RulerPattern,
    /// Optional span identifier stored on matched [`SpanRecord::id`].
    pub id: Option<String>,
}

impl SpanRulerPattern {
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
    pub fn token(label: impl Into<String>, pattern: Vec<crate::matcher::TokenPattern>) -> Self {
        Self {
            label: label.into(),
            pattern: RulerPattern::Token(pattern),
            id: None,
        }
    }

    /// Attach an optional identifier to this pattern entry.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
}

/// Custom span filter closure signature for [`SpanFilterPolicy::Custom`].
pub type CustomSpanFilterFn = Arc<dyn Fn(&[SpanRecord]) -> Vec<SpanRecord> + Send + Sync>;

/// Conflict resolution strategy applied to `doc.spans` and `doc.ents` by [`SpanRuler`].
#[derive(Clone, Default)]
pub enum SpanFilterPolicy {
    /// Keep all spans including overlaps (`None` in Python spaCy).
    #[default]
    None,
    /// Resolve overlaps via `filter_spans` (`spacy.first_longest_spans_filter.v1`).
    FilterSpans,
    /// Prefer new spans over overlapping existing spans (`spacy.prioritize_new_ents_filter.v1`).
    PrioritizeNewEnts,
    /// Preserve existing spans over overlapping new spans (`spacy.prioritize_existing_ents_filter.v1`).
    PrioritizeExistingEnts,
    /// User-supplied non-serializable filter receiving combined `[existing..., matches...]`.
    Custom(CustomSpanFilterFn),
}

impl fmt::Debug for SpanFilterPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("SpanFilterPolicy::None"),
            Self::FilterSpans => f.write_str("SpanFilterPolicy::FilterSpans"),
            Self::PrioritizeNewEnts => f.write_str("SpanFilterPolicy::PrioritizeNewEnts"),
            Self::PrioritizeExistingEnts => f.write_str("SpanFilterPolicy::PrioritizeExistingEnts"),
            Self::Custom(_) => f.write_str("SpanFilterPolicy::Custom(<fn>)"),
        }
    }
}

impl SpanFilterPolicy {
    /// Wrap a `Send + Sync` closure into [`SpanFilterPolicy::Custom`].
    #[must_use]
    pub fn custom<F>(func: F) -> Self
    where
        F: Fn(&[SpanRecord]) -> Vec<SpanRecord> + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(func))
    }

    /// Return `true` if this policy contains a non-serializable custom closure.
    #[must_use]
    pub const fn is_custom(&self) -> bool {
        matches!(self, Self::Custom(_))
    }

    /// Return the registered config identifier string, if serializable and non-`None`.
    #[must_use]
    pub const fn config_name(&self) -> Option<&'static str> {
        match self {
            Self::None | Self::Custom(_) => None,
            Self::FilterSpans => Some(FIRST_LONGEST_SPANS_FILTER),
            Self::PrioritizeNewEnts => Some(PRIORITIZE_NEW_ENTS_FILTER),
            Self::PrioritizeExistingEnts => Some(PRIORITIZE_EXISTING_ENTS_FILTER),
        }
    }

    /// Parse a registered filter identifier string into a [`SpanFilterPolicy`].
    pub fn from_registered_name(name: &str) -> Result<Self> {
        match name {
            FIRST_LONGEST_SPANS_FILTER => Ok(Self::FilterSpans),
            PRIORITIZE_NEW_ENTS_FILTER => Ok(Self::PrioritizeNewEnts),
            PRIORITIZE_EXISTING_ENTS_FILTER => Ok(Self::PrioritizeExistingEnts),
            _ => Err(SpacyError::Config(format!(
                "unsupported SpanRuler filter '{name}'"
            ))),
        }
    }
}

/// Configuration options for [`SpanRuler`].
///
/// Mirrors upstream `SpanRuler.__init__` defaults (`overwrite: false`, `spans_key: Some("ruler")`,
/// `spans_filter: None`, `annotate_ents: false`, `ents_filter: FilterSpans`). Note that the
/// `"span_ruler"` factory `default_config` sets `"overwrite": true` per upstream `factories.py`.
#[derive(Debug, Clone)]
pub struct SpanRulerOptions {
    /// Target `Doc::spans` group key (`None` disables writing to `doc.spans`).
    pub spans_key: Option<String>,
    /// Filter applied when writing to `doc.spans[spans_key]`.
    pub spans_filter: SpanFilterPolicy,
    /// Whether matched spans are also written to `doc.ents`.
    pub annotate_ents: bool,
    /// Filter applied when writing to `doc.ents`.
    pub ents_filter: SpanFilterPolicy,
    /// Token attribute matched by the internal [`PhraseMatcher`].
    pub phrase_matcher_attr: AttrId,
    /// Whether strict token pattern validation is enabled.
    pub validate: bool,
    /// Whether existing spans/entities are cleared before applying new matches.
    pub overwrite: bool,
}

impl Default for SpanRulerOptions {
    fn default() -> Self {
        Self {
            spans_key: Some(String::from(DEFAULT_SPANS_KEY)),
            spans_filter: SpanFilterPolicy::None,
            annotate_ents: false,
            ents_filter: SpanFilterPolicy::FilterSpans,
            phrase_matcher_attr: AttrId::Orth,
            validate: false,
            overwrite: false,
        }
    }
}

impl SpanRulerOptions {
    /// Create default [`SpanRulerOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn filter_span_records_first_longest(spans: &[SpanRecord]) -> Vec<SpanRecord> {
    let mut indexed: Vec<(usize, SpanRecord)> = spans
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| s.start < s.end)
        .collect();
    if indexed.is_empty() {
        return Vec::new();
    }
    indexed.sort_by_key(|(orig_idx, s)| (Reverse(s.end - s.start), s.start, *orig_idx));
    let max_end = indexed.iter().map(|(_, s)| s.end).max().unwrap_or(0);
    let mut occupied = vec![false; max_end];
    let mut selected = Vec::new();
    for (_, span) in indexed {
        if occupied[span.start..span.end].iter().all(|&used| !used) {
            for slot in &mut occupied[span.start..span.end] {
                *slot = true;
            }
            selected.push(span);
        }
    }
    selected.sort_by_key(|s| (s.start, s.end));
    selected
}

fn filter_prioritize_new(existing: &[SpanRecord], new_spans: &[SpanRecord]) -> Vec<SpanRecord> {
    let mut sorted_new: Vec<(usize, SpanRecord)> = new_spans
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| s.start < s.end)
        .collect();
    sorted_new.sort_by_key(|(orig_idx, s)| (Reverse(s.end - s.start), s.start, *orig_idx));

    let max_end = existing
        .iter()
        .chain(new_spans.iter())
        .map(|s| s.end)
        .max()
        .unwrap_or(0);
    let mut seen = vec![false; max_end];
    let mut kept_existing: Vec<SpanRecord> = existing.to_vec();
    let mut selected_new: Vec<SpanRecord> = Vec::new();

    for (_, span) in sorted_new {
        if seen[span.start..span.end].iter().all(|&used| !used) {
            selected_new.push(span);
            kept_existing.retain(|e| !(e.start < span.end && e.end > span.start));
            for slot in &mut seen[span.start..span.end] {
                *slot = true;
            }
        }
    }
    kept_existing.extend(selected_new);
    kept_existing.sort_by_key(|s| (s.start, s.end));
    kept_existing
}

fn filter_prioritize_existing(
    existing: &[SpanRecord],
    new_spans: &[SpanRecord],
) -> Vec<SpanRecord> {
    let mut sorted_new: Vec<(usize, SpanRecord)> = new_spans
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| s.start < s.end)
        .collect();
    sorted_new.sort_by_key(|(orig_idx, s)| (Reverse(s.end - s.start), s.start, *orig_idx));

    let max_end = existing
        .iter()
        .chain(new_spans.iter())
        .map(|s| s.end)
        .max()
        .unwrap_or(0);
    let mut seen = vec![false; max_end];
    for e in existing {
        if e.start < e.end && e.end <= max_end {
            for slot in &mut seen[e.start..e.end] {
                *slot = true;
            }
        }
    }
    let mut result = existing.to_vec();
    for (_, span) in sorted_new {
        if seen[span.start..span.end].iter().all(|&used| !used) {
            result.push(span);
            for slot in &mut seen[span.start..span.end] {
                *slot = true;
            }
        }
    }
    result.sort_by_key(|s| (s.start, s.end));
    result
}

fn apply_filter(
    policy: &SpanFilterPolicy,
    existing: &[SpanRecord],
    matches: &[SpanRecord],
) -> Vec<SpanRecord> {
    match policy {
        SpanFilterPolicy::None => {
            let mut out = Vec::with_capacity(existing.len() + matches.len());
            out.extend_from_slice(existing);
            out.extend_from_slice(matches);
            out
        }
        SpanFilterPolicy::FilterSpans => {
            let mut combined = Vec::with_capacity(existing.len() + matches.len());
            combined.extend_from_slice(existing);
            combined.extend_from_slice(matches);
            filter_span_records_first_longest(&combined)
        }
        SpanFilterPolicy::PrioritizeNewEnts => filter_prioritize_new(existing, matches),
        SpanFilterPolicy::PrioritizeExistingEnts => filter_prioritize_existing(existing, matches),
        SpanFilterPolicy::Custom(func) => {
            let mut combined = Vec::with_capacity(existing.len() + matches.len());
            combined.extend_from_slice(existing);
            combined.extend_from_slice(matches);
            func(&combined)
        }
    }
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    let base = key.split('.').next().unwrap_or(key);
    exclude.iter().any(|&item| item == key || item == base)
}

fn encode_filter_config(policy: &SpanFilterPolicy) -> ConfigValue {
    match policy.config_name() {
        Some(name) => {
            let mut sec = ConfigSection::new();
            sec.insert("@misc", ConfigValue::String(String::from(name)));
            ConfigValue::Section(sec)
        }
        None => ConfigValue::Null,
    }
}

fn parse_filter_config(
    val: Option<&ConfigValue>,
    default: SpanFilterPolicy,
) -> Result<SpanFilterPolicy> {
    match val {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::String(s)) => SpanFilterPolicy::from_registered_name(s),
        Some(ConfigValue::Section(sec)) => match sec.get("@misc") {
            Some(ConfigValue::String(s)) => SpanFilterPolicy::from_registered_name(s),
            other => Err(SpacyError::Config(format!(
                "expected '@misc' string in SpanRuler filter section, found {other:?}"
            ))),
        },
        Some(other) => Err(SpacyError::Config(format!(
            "expected filter name string, '@misc' section, or null for SpanRuler filter, found {other:?}"
        ))),
    }
}

/// Rule-based span extraction component targeting `Doc::spans` and optionally `Doc::ents`.
#[derive(Debug)]
pub struct SpanRuler {
    vocab: Arc<Vocab>,
    tokenizer: Tokenizer,
    name: String,
    matcher: Matcher,
    phrase_matcher: PhraseMatcher,
    patterns: Vec<SpanRulerPattern>,
    match_label_id_map: BTreeMap<HashId, (String, String)>,
    spans_key: Option<String>,
    spans_filter: SpanFilterPolicy,
    annotate_ents: bool,
    ents_filter: SpanFilterPolicy,
    phrase_matcher_attr: AttrId,
    validate: bool,
    overwrite: bool,
}

impl SpanRuler {
    /// Construct a [`SpanRuler`] with default [`SpanRulerOptions`].
    pub fn new(vocab: Arc<Vocab>, name: impl Into<String>) -> Result<Self> {
        Self::with_options(vocab, name, SpanRulerOptions::default())
    }

    /// Construct a [`SpanRuler`] with explicit [`SpanRulerOptions`].
    pub fn with_options(
        vocab: Arc<Vocab>,
        name: impl Into<String>,
        options: SpanRulerOptions,
    ) -> Result<Self> {
        let lang = vocab.lang().to_string();
        let tokenizer = default_tokenizer_for_lang(&lang, Arc::clone(&vocab))?;
        Self::with_options_and_tokenizer(vocab, tokenizer, name, options)
    }

    /// Construct a [`SpanRuler`] with an explicit [`Tokenizer`] for phrase patterns.
    pub fn with_options_and_tokenizer(
        vocab: Arc<Vocab>,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        options: SpanRulerOptions,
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
            match_label_id_map: BTreeMap::new(),
            spans_key: options.spans_key,
            spans_filter: options.spans_filter,
            annotate_ents: options.annotate_ents,
            ents_filter: options.ents_filter,
            phrase_matcher_attr: options.phrase_matcher_attr,
            validate: options.validate,
            overwrite: options.overwrite,
        })
    }

    /// Replace the internal [`Tokenizer`] used to tokenize phrase patterns.
    #[must_use]
    pub fn with_tokenizer(mut self, tokenizer: Tokenizer) -> Self {
        self.tokenizer = tokenizer;
        self
    }

    /// Update the internal [`Tokenizer`] in place.
    pub fn set_tokenizer(&mut self, tokenizer: Tokenizer) {
        self.tokenizer = tokenizer;
    }

    /// Return the configured `spans_key`.
    #[must_use]
    pub fn spans_key(&self) -> Option<&str> {
        self.spans_key.as_deref()
    }

    /// Return whether `doc.ents` is also populated.
    #[must_use]
    pub const fn annotate_ents(&self) -> bool {
        self.annotate_ents
    }

    /// Return whether existing spans/entities are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Return the configured `spans_filter`.
    #[must_use]
    pub fn spans_filter(&self) -> &SpanFilterPolicy {
        &self.spans_filter
    }

    /// Update `spans_filter`.
    pub fn set_spans_filter(&mut self, policy: SpanFilterPolicy) {
        self.spans_filter = policy;
    }

    /// Return the configured `ents_filter`.
    #[must_use]
    pub fn ents_filter(&self) -> &SpanFilterPolicy {
        &self.ents_filter
    }

    /// Update `ents_filter`.
    pub fn set_ents_filter(&mut self, policy: SpanFilterPolicy) {
        self.ents_filter = policy;
    }

    /// Return all registered patterns in insertion order.
    #[must_use]
    pub fn patterns(&self) -> &[SpanRulerPattern] {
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

    /// Return all distinct span labels in deterministic ascending order.
    #[must_use]
    pub fn labels(&self) -> Vec<String> {
        let unique: BTreeSet<&str> = self.patterns.iter().map(|p| p.label.as_str()).collect();
        unique.into_iter().map(String::from).collect()
    }

    /// Return all distinct pattern IDs in deterministic ascending order.
    #[must_use]
    pub fn ids(&self) -> Vec<String> {
        let unique: BTreeSet<&str> = self
            .patterns
            .iter()
            .filter_map(|p| p.id.as_deref())
            .collect();
        unique.into_iter().map(String::from).collect()
    }

    fn internal_match_key(label: &str, id: &str) -> String {
        format!("{label}\0{id}")
    }

    fn register_single_pattern(&mut self, entry: &SpanRulerPattern) -> Result<()> {
        let id_str = entry.id.as_deref().unwrap_or("");
        let key = Self::internal_match_key(&entry.label, id_str);
        let match_id = match &entry.pattern {
            RulerPattern::Phrase(text) => {
                let doc = self.tokenizer.tokenize(text)?;
                self.phrase_matcher.add(&key, &[&doc])?
            }
            RulerPattern::Token(tokens) => self.matcher.add(&key, vec![tokens.clone()])?,
        };
        self.match_label_id_map
            .insert(match_id, (entry.label.clone(), id_str.to_string()));
        Ok(())
    }

    /// Add a single [`SpanRulerPattern`].
    pub fn add(&mut self, pattern: SpanRulerPattern) -> Result<()> {
        self.add_patterns(vec![pattern])
    }

    /// Add multiple [`SpanRulerPattern`] entries.
    pub fn add_patterns(&mut self, patterns: Vec<SpanRulerPattern>) -> Result<()> {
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
        let id_str = id.as_deref().unwrap_or("");
        let key = Self::internal_match_key(&label, id_str);
        let match_id = self.phrase_matcher.add(&key, docs)?;
        self.match_label_id_map
            .insert(match_id, (label.clone(), id_str.to_string()));
        for doc in docs {
            self.patterns.push(SpanRulerPattern {
                label: label.clone(),
                pattern: RulerPattern::Phrase(doc.text().to_string()),
                id: id.clone(),
            });
        }
        Ok(())
    }

    /// Parse and add patterns from a JSON array string.
    pub fn add_patterns_from_json(&mut self, json_str: &str) -> Result<()> {
        let parsed: ExtValue = json_loads(json_str)?;
        let ExtValue::Array(items) = parsed else {
            return Err(SpacyError::domain(
                "E097",
                "Invalid patterns JSON: expected an array of pattern objects.",
            ));
        };
        self.load_patterns_from_ext_list(&items)
    }

    /// Remove all patterns with matching `label`, returning `E1024` if absent.
    pub fn remove(&mut self, label: &str) -> Result<()> {
        let orig_len = self.patterns.len();
        let remaining: Vec<SpanRulerPattern> = self
            .patterns
            .iter()
            .filter(|p| p.label != label)
            .cloned()
            .collect();
        if remaining.len() == orig_len {
            return Err(SpacyError::domain(
                "E1024",
                format!(
                    "A pattern with label '{label}' is not present in '{}' patterns.",
                    self.name
                ),
            ));
        }
        self.clear()?;
        self.add_patterns(remaining)
    }

    /// Remove all patterns with matching `pattern_id`, returning `E1024` if absent.
    pub fn remove_by_id(&mut self, pattern_id: &str) -> Result<()> {
        let orig_len = self.patterns.len();
        let remaining: Vec<SpanRulerPattern> = self
            .patterns
            .iter()
            .filter(|p| p.id.as_deref() != Some(pattern_id))
            .cloned()
            .collect();
        if remaining.len() == orig_len {
            return Err(SpacyError::domain(
                "E1024",
                format!(
                    "A pattern with ID '{pattern_id}' is not present in '{}' patterns.",
                    self.name
                ),
            ));
        }
        self.clear()?;
        self.add_patterns(remaining)
    }

    /// Remove all patterns and reset the internal matchers.
    pub fn clear(&mut self) -> Result<()> {
        self.patterns.clear();
        self.match_label_id_map.clear();
        self.matcher = Matcher::with_validate(Arc::clone(&self.vocab), self.validate);
        self.phrase_matcher = PhraseMatcher::with_options(
            Arc::clone(&self.vocab),
            self.phrase_matcher_attr,
            self.validate,
        )?;
        Ok(())
    }

    /// Predict deduplicated, deterministically sorted [`SpanRecord`] matches without mutating `doc`.
    pub fn predict(&self, doc: &Doc) -> Result<Vec<SpanRecord>> {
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

        let mut dedup: BTreeSet<(usize, usize, HashId, HashId)> = BTreeSet::new();
        let strings = doc.vocab().strings();

        if !self.matcher.is_empty() {
            for m in self.matcher.call(doc)? {
                if m.start < m.end
                    && let Some((label, id)) = self.match_label_id_map.get(&m.match_id)
                {
                    let label_id = strings.add(label)?;
                    let span_id = if id.is_empty() { 0 } else { strings.add(id)? };
                    dedup.insert((m.start, m.end, label_id, span_id));
                }
            }
        }
        if !self.phrase_matcher.is_empty() {
            for m in self.phrase_matcher.call(doc)? {
                if m.start < m.end
                    && let Some((label, id)) = self.match_label_id_map.get(&m.match_id)
                {
                    let label_id = strings.add(label)?;
                    let span_id = if id.is_empty() { 0 } else { strings.add(id)? };
                    dedup.insert((m.start, m.end, label_id, span_id));
                }
            }
        }

        Ok(dedup
            .into_iter()
            .map(|(start, end, label, id)| SpanRecord {
                start,
                end,
                label,
                kb_id: 0,
                id,
            })
            .collect())
    }

    /// Write matched spans into `doc.spans[spans_key]` and optionally `doc.ents`.
    pub fn set_annotations(&self, doc: &mut Doc, matches: &[SpanRecord]) -> Result<()> {
        if let Some(key) = &self.spans_key {
            let existing: Vec<SpanRecord> = if !self.overwrite {
                match doc.spans().get(key) {
                    Some(g) => g.records().to_vec(),
                    None => Vec::new(),
                }
            } else {
                Vec::new()
            };
            let final_spans = apply_filter(&self.spans_filter, &existing, matches);
            let group = SpanGroup::with_spans(key.clone(), final_spans);
            doc.set_span_group(key.clone(), group)?;
        }

        if self.annotate_ents {
            let existing: Vec<SpanRecord> = if !self.overwrite {
                doc.ents()
                    .into_iter()
                    .map(|s| SpanRecord {
                        start: s.start(),
                        end: s.end(),
                        label: s.label(),
                        kb_id: s.kb_id(),
                        id: s.id(),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut filtered = apply_filter(&self.ents_filter, &existing, matches);
            filtered.sort_by_key(|s| (s.start, s.end));
            doc.set_ents(&filtered, SetEntsDefault::Outside)
                .map_err(|err| {
                    if err.code() == Some("E1010") {
                        SpacyError::domain(
                            "E854",
                            "Unable to set doc.ents. Check that the 'ents_filter' does not permit overlapping spans.",
                        )
                    } else {
                        err
                    }
                })?;
        }

        Ok(())
    }

    fn ensure_serializable_filters(&self) -> Result<()> {
        if self.spans_filter.is_custom() || self.ents_filter.is_custom() {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "cannot serialize SpanRuler '{}' with a Custom span filter closure",
                    self.name
                ),
            });
        }
        Ok(())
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
            parsed.push(SpanRulerPattern { label, pattern, id });
        }
        self.add_patterns(parsed)
    }
}

impl Pipe for SpanRuler {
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
        SpanRuler::labels(self)
    }

    fn cfg(&self) -> Option<ConfigSection> {
        let mut sec = ConfigSection::new();
        sec.insert(
            "spans_key",
            match &self.spans_key {
                Some(k) => ConfigValue::String(k.clone()),
                None => ConfigValue::Null,
            },
        );
        sec.insert("spans_filter", encode_filter_config(&self.spans_filter));
        sec.insert("annotate_ents", ConfigValue::Bool(self.annotate_ents));
        sec.insert("ents_filter", encode_filter_config(&self.ents_filter));
        sec.insert(
            "phrase_matcher_attr",
            if self.phrase_matcher_attr == AttrId::Orth {
                ConfigValue::Null
            } else {
                ConfigValue::String(self.phrase_matcher_attr.as_str().to_string())
            },
        );
        sec.insert("validate", ConfigValue::Bool(self.validate));
        sec.insert("overwrite", ConfigValue::Bool(self.overwrite));
        Some(sec)
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.ensure_serializable_filters()?;
        let ext_patterns = self.patterns_as_ext();
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert(
            "patterns",
            Box::new(move || Ok(json_dumps(&ext_patterns)?.into_bytes())),
        );
        to_bytes_map(&getters, exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.ensure_serializable_filters()?;
        let bundle: BTreeMap<String, Vec<u8>> = msgpack_loads(bytes)?;
        if !is_excluded("patterns", exclude)
            && let Some(raw) = bundle.get("patterns")
        {
            let text = std::str::from_utf8(raw).map_err(|err| SpacyError::Serialization {
                format: "json",
                message: format!("invalid UTF-8 in SpanRuler patterns payload: {err}"),
            })?;
            self.clear()?;
            let items: Vec<ExtValue> = json_loads(text)?;
            self.load_patterns_from_ext_list(&items)?;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.ensure_serializable_filters()?;
        let dir = ensure_path(path);
        if !dir.exists() {
            fs::create_dir_all(&dir)?;
        }
        if !is_excluded("patterns", exclude) {
            write_jsonl(dir.join("patterns"), self.patterns_as_ext().iter())?;
        }
        Ok(())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.ensure_serializable_filters()?;
        let dir = ensure_path(path);
        if !is_excluded("patterns", exclude) {
            let pat_file = dir.join("patterns");
            let mut items = Vec::new();
            for row in read_jsonl::<ExtValue>(&pat_file)? {
                items.push(row?);
            }
            self.clear()?;
            self.load_patterns_from_ext_list(&items)?;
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

/// Build the canonical [`FactoryMeta`] for `"span_ruler"`.
#[must_use]
pub fn span_ruler_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert(
        "spans_key",
        ConfigValue::String(String::from(DEFAULT_SPANS_KEY)),
    );
    default_cfg.insert("spans_filter", ConfigValue::Null);
    default_cfg.insert("annotate_ents", ConfigValue::Bool(false));
    let mut ents_filter_sec = ConfigSection::new();
    ents_filter_sec.insert(
        "@misc",
        ConfigValue::String(String::from(FIRST_LONGEST_SPANS_FILTER)),
    );
    default_cfg.insert("ents_filter", ConfigValue::Section(ents_filter_sec));
    default_cfg.insert("phrase_matcher_attr", ConfigValue::Null);
    default_cfg.insert("validate", ConfigValue::Bool(false));
    default_cfg.insert("overwrite", ConfigValue::Bool(true));

    let mut weights = BTreeMap::new();
    weights.insert(format!("spans_{DEFAULT_SPANS_KEY}_f"), Some(1.0));
    weights.insert(format!("spans_{DEFAULT_SPANS_KEY}_p"), Some(0.0));
    weights.insert(format!("spans_{DEFAULT_SPANS_KEY}_r"), Some(0.0));
    weights.insert(format!("spans_{DEFAULT_SPANS_KEY}_per_type"), None);

    FactoryMeta::new("span_ruler")
        .with_assigns(["doc.spans"])
        .with_default_config(default_cfg)
        .with_default_score_weights(weights)
}

/// Register the `"span_ruler"` factory in `registry`.
pub fn register_span_ruler_factory(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory("span_ruler", span_ruler_factory_meta(), |ctx| {
        let spans_key = match ctx.pipe_cfg().get("spans_key") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::String(s)) => Some(s.clone()),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string or null for span_ruler.spans_key, found {other:?}"
                )));
            }
        };
        let spans_filter =
            parse_filter_config(ctx.pipe_cfg().get("spans_filter"), SpanFilterPolicy::None)?;
        let annotate_ents = match ctx.pipe_cfg().get("annotate_ents") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for span_ruler.annotate_ents, found {other:?}"
                )));
            }
        };
        let ents_filter = parse_filter_config(
            ctx.pipe_cfg().get("ents_filter"),
            SpanFilterPolicy::FilterSpans,
        )?;
        let phrase_matcher_attr =
            parse_phrase_attr_config(ctx.pipe_cfg().get("phrase_matcher_attr"))?;
        let validate = match ctx.pipe_cfg().get("validate") {
            None | Some(ConfigValue::Null) => false,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for span_ruler.validate, found {other:?}"
                )));
            }
        };
        let overwrite = match ctx.pipe_cfg().get("overwrite") {
            None | Some(ConfigValue::Null) => true,
            Some(ConfigValue::Bool(b)) => *b,
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected bool for span_ruler.overwrite, found {other:?}"
                )));
            }
        };

        let tokenizer = default_tokenizer_for_lang(ctx.lang(), Arc::clone(ctx.vocab()))?;
        let ruler = SpanRuler::with_options_and_tokenizer(
            Arc::clone(ctx.vocab()),
            tokenizer,
            ctx.name(),
            SpanRulerOptions {
                spans_key,
                spans_filter,
                annotate_ents,
                ents_filter,
                phrase_matcher_attr,
                validate,
                overwrite,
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
    fn span_ruler_overlaps_filter_policies_annotate_ents_custom_guard_and_serialization() {
        assert_send_sync::<SpanRuler>();

        let vocab = Arc::new(Vocab::with_options(VocabOptions {
            lang: String::from("en"),
            ..VocabOptions::default()
        }));

        // Default SpanRuler preserves overlapping spans in doc.spans["ruler"] and annotates ents when enabled.
        let mut ruler = SpanRuler::with_options(
            Arc::clone(&vocab),
            "span_ruler",
            SpanRulerOptions {
                annotate_ents: true,
                ..SpanRulerOptions::default()
            },
        )
        .unwrap();
        assert!(!ruler.overwrite());

        ruler
            .add_patterns(vec![
                SpanRulerPattern::phrase("GPE", "New York").with_id("ny"),
                SpanRulerPattern::phrase("GPE", "New York City").with_id("nyc"),
            ])
            .unwrap();
        assert_eq!(ruler.len(), 2);
        assert_eq!(ruler.ids(), vec!["ny", "nyc"]);

        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Welcome", "to", "New", "York", "City"],
            None,
        )
        .unwrap();
        ruler.call(&mut doc).unwrap();
        // SpanFilterPolicy::None preserves both overlapping spans in doc.spans["ruler"].
        assert_eq!(doc.spans_for("ruler").unwrap().unwrap().len(), 2);
        // ents_filter defaults to FilterSpans -> longest span "New York City" wins in doc.ents.
        assert_eq!(doc.ents().len(), 1);
        assert_eq!(doc.ents()[0].text(), "New York City");

        // Switching spans_filter to FilterSpans filters overlaps without duplicating existing spans.
        ruler.set_spans_filter(SpanFilterPolicy::FilterSpans);
        ruler.call(&mut doc).unwrap();
        assert_eq!(doc.spans_for("ruler").unwrap().unwrap().len(), 1);
        assert_eq!(
            doc.spans_for("ruler").unwrap().unwrap()[0].text(),
            "New York City"
        );

        // Overlapping ents with SpanFilterPolicy::None raises E854.
        let mut bad_ent_ruler = SpanRuler::with_options(
            Arc::clone(&vocab),
            "span_ruler",
            SpanRulerOptions {
                annotate_ents: true,
                ents_filter: SpanFilterPolicy::None,
                ..SpanRulerOptions::default()
            },
        )
        .unwrap();
        bad_ent_ruler
            .add_patterns(vec![
                SpanRulerPattern::phrase("GPE", "New York"),
                SpanRulerPattern::phrase("GPE", "New York City"),
            ])
            .unwrap();
        let mut doc_overlap = Doc::from_words(
            Arc::clone(&vocab),
            &["Welcome", "to", "New", "York", "City"],
            None,
        )
        .unwrap();
        assert_eq!(
            bad_ent_ruler.call(&mut doc_overlap).unwrap_err().code(),
            Some("E854")
        );

        // Custom filter runs cleanly but refuses serialization with SpacyError::Serialization.
        let mut custom_ruler = SpanRuler::with_options(
            Arc::clone(&vocab),
            "span_ruler",
            SpanRulerOptions {
                spans_filter: SpanFilterPolicy::custom(|spans| {
                    spans.iter().copied().take(1).collect()
                }),
                ..SpanRulerOptions::default()
            },
        )
        .unwrap();
        custom_ruler
            .add(SpanRulerPattern::phrase("GPE", "New York").with_id("ny"))
            .unwrap();
        assert!(matches!(
            custom_ruler.to_bytes(&[]),
            Err(SpacyError::Serialization { .. })
        ));

        // remove_by_id & E1024.
        assert_eq!(
            ruler.remove_by_id("absent").unwrap_err().code(),
            Some("E1024")
        );
        ruler.remove_by_id("ny").unwrap();
        assert_eq!(ruler.len(), 1);

        // Bytes and disk roundtrip.
        let bytes = ruler.to_bytes(&[]).unwrap();
        let mut restored = SpanRuler::new(Arc::clone(&vocab), "span_ruler").unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.len(), 1);

        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("spacy_rules_sr_{}_{id}", std::process::id()));
        ruler.to_disk(&dir, &[]).unwrap();
        let mut from_disk = SpanRuler::new(Arc::clone(&vocab), "span_ruler").unwrap();
        from_disk.from_disk(&dir, &[]).unwrap();
        assert_eq!(from_disk.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
