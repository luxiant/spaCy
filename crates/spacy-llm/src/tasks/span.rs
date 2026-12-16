//! Shared span-extraction compositional core ([`SpanTaskCore`]), Chain-of-Thought span reason
//! model ([`SpanReason`]), UTF-8 character-offset substring matching, and example label
//! consistency checkers (`spacy.LabelCheck.v1`, `spacy.LabelCheckCoT.v1`) (`DQ-331`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::{AlignmentMode, Doc};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::ConfigValue;
use spacy_infra::error::Result;

use crate::diag::warn_llm;
use crate::error::{config_err, invalid_input_err};
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::LabelledTaskCore;
use crate::tasks::sharding::shard_text;
use crate::templates::TemplateContext;
use crate::ty::{DocPrompts, FewShotExample, ShardSpan};

// DD:DQ-331 — Implement compositional SpanTaskCore (standard and CoT parsing, safe warning-based skip recovery) and LabelCheck.v1 / LabelCheckCoT.v1 consistency validators.

/// Canonical `@llm_misc` registry identifier for non-CoT example label consistency checks.
pub const LABEL_CHECK_NAME: &str = "spacy.LabelCheck.v1";
/// Canonical `@llm_misc` registry identifier for CoT example label consistency checks.
pub const LABEL_CHECK_COT_NAME: &str = "spacy.LabelCheckCoT.v1";

/// Response parsing strategy for span-extraction tasks (`v1`/`v2` standard vs `v3` CoT).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SpanParsingMode {
    /// Non-CoT `<LABEL>: phrase1, phrase2` line format (`v1`/`v2`).
    #[default]
    Standard,
    /// Chain-of-Thought `<index>. <text> | <True|False> | <label> | <reason>` format (`v3`).
    ChainOfThought,
}

impl SpanParsingMode {
    /// Return a stable configuration string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::ChainOfThought => "cot",
        }
    }

    /// Parse a [`SpanParsingMode`] from its configuration string.
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "cot" | "chain_of_thought" => Ok(Self::ChainOfThought),
            other => Err(config_err(format!(
                "unsupported span parsing mode '{other}'; expected 'standard' or 'cot'"
            ))),
        }
    }
}

/// Label-consistency checker variant matching `spacy.LabelCheck.v1` and `spacy.LabelCheckCoT.v1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SpanLabelCheckKind {
    /// Non-CoT `spacy.LabelCheck.v1` checking `example.entities` map keys.
    #[default]
    Standard,
    /// CoT `spacy.LabelCheckCoT.v1` checking `example.spans` items.
    ChainOfThought,
}

impl SpanLabelCheckKind {
    /// Return the canonical `@llm_misc` identifier for this checker.
    #[must_use]
    pub const fn registry_name(self) -> &'static str {
        match self {
            Self::Standard => LABEL_CHECK_NAME,
            Self::ChainOfThought => LABEL_CHECK_COT_NAME,
        }
    }
}

/// Structured Chain-of-Thought span entry corresponding to upstream `SpanReason`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanReason {
    /// Extracted surface text substring.
    pub text: String,
    /// Whether the span is classified as a positive entity/span (`true`) or negative (`false`).
    pub is_entity: bool,
    /// Assigned label (or `==NONE==` when `is_entity` is `false`).
    pub label: String,
    /// Free-text explanation for the classification decision.
    pub reason: String,
}

impl SpanReason {
    /// Construct a new [`SpanReason`].
    #[must_use]
    pub fn new(
        text: impl Into<String>,
        is_entity: bool,
        label: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            text: text.into(),
            is_entity,
            label: label.into(),
            reason: reason.into(),
        }
    }

    /// Parse a single CoT response line (for example
    /// `"1. Golden State Warriors | True | BASKETBALL_TEAM | is a basketball team"`).
    pub fn parse_line(line: &str, sep: &str) -> Result<Self> {
        let mut clean = line.trim();
        if clean.is_empty() {
            return Err(invalid_input_err("empty CoT span reason line"));
        }
        // Strip optional leading numbered list prefix such as "1. " or "12. " before the first separator.
        if let Some(first_part) = clean.split(sep).next()
            && let Some((prefix, _)) = first_part.split_once('.')
            && !prefix.trim().is_empty()
            && prefix.trim().bytes().all(|b| b.is_ascii_digit())
            && let Some((_, rest)) = clean.split_once('.')
        {
            clean = rest.trim();
        }

        let parts: Vec<&str> = clean.split(sep).map(str::trim).collect();
        if parts.len() != 4 {
            return Err(invalid_input_err(format!(
                "unable to parse CoT span line into 4 '{sep}'-separated fields: {line}"
            )));
        }

        let is_entity = match parts[1].to_ascii_lowercase().as_str() {
            "true" => true,
            "false" => false,
            other => {
                return Err(invalid_input_err(format!(
                    "invalid boolean '{other}' in CoT span line: {line}"
                )));
            }
        };

        Ok(Self {
            text: parts[0].to_string(),
            is_entity,
            label: parts[2].to_string(),
            reason: parts[3].to_string(),
        })
    }

    /// Format this entry into canonical CoT output line syntax (`text | True | LABEL | reason`).
    #[must_use]
    pub fn format_line(&self, sep: &str) -> String {
        let bool_str = if self.is_entity { "True" } else { "False" };
        format!(
            "{} {sep} {bool_str} {sep} {} {sep} {}",
            self.text, self.label, self.reason
        )
    }

    /// Convert this [`SpanReason`] to a crate-neutral [`ExtValue::Map`].
    #[must_use]
    pub fn to_ext_value(&self) -> ExtValue {
        let mut map = BTreeMap::new();
        map.insert(String::from("text"), ExtValue::String(self.text.clone()));
        map.insert(String::from("is_entity"), ExtValue::Bool(self.is_entity));
        map.insert(String::from("label"), ExtValue::String(self.label.clone()));
        map.insert(
            String::from("reason"),
            ExtValue::String(self.reason.clone()),
        );
        ExtValue::Map(map)
    }

    /// Reconstruct a [`SpanReason`] from an [`ExtValue::Map`].
    pub fn from_ext_value(val: &ExtValue) -> Result<Self> {
        let ExtValue::Map(map) = val else {
            return Err(invalid_input_err("expected ExtValue::Map for SpanReason"));
        };
        let text = match map.get("text") {
            Some(ExtValue::String(s)) => s.clone(),
            _ => return Err(invalid_input_err("SpanReason missing string 'text'")),
        };
        let is_entity = match map.get("is_entity") {
            Some(ExtValue::Bool(b)) => *b,
            _ => return Err(invalid_input_err("SpanReason missing bool 'is_entity'")),
        };
        let label = match map.get("label") {
            Some(ExtValue::String(s)) => s.clone(),
            _ => return Err(invalid_input_err("SpanReason missing string 'label'")),
        };
        let reason = match map.get("reason") {
            Some(ExtValue::String(s)) => s.clone(),
            _ => return Err(invalid_input_err("SpanReason missing string 'reason'")),
        };
        Ok(Self {
            text,
            is_entity,
            label,
            reason,
        })
    }
}

/// Parse an alignment mode string (`"strict"`, `"contract"`, `"expand"`).
pub fn parse_alignment_mode(mode: &str) -> Result<AlignmentMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "strict" => Ok(AlignmentMode::Strict),
        "contract" => Ok(AlignmentMode::Contract),
        "expand" => Ok(AlignmentMode::Expand),
        other => Err(config_err(format!(
            "unsupported alignment_mode '{other}'; supported modes: strict, contract, expand"
        ))),
    }
}

/// Return the canonical string name of an [`AlignmentMode`].
#[must_use]
pub const fn alignment_mode_str(mode: AlignmentMode) -> &'static str {
    match mode {
        AlignmentMode::Strict => "strict",
        AlignmentMode::Contract => "contract",
        AlignmentMode::Expand => "expand",
    }
}

/// Find UTF-8 character-offset `(start_char, end_char)` spans for each unique non-empty substring
/// in `text`, matching upstream `spacy_llm.tasks.util.find_substrings`.
#[must_use]
pub fn find_substrings_char_offsets(
    text: &str,
    substrings: &[String],
    case_sensitive: bool,
    single_match: bool,
    find_after_char: usize,
) -> Vec<(usize, usize)> {
    let text_chars: Vec<char> = text.chars().collect();
    if text_chars.is_empty() || find_after_char >= text_chars.len() {
        return Vec::new();
    }

    // Build normalized search sequence + mapping from normalized char position to original char offset.
    let (haystack, norm_to_orig): (Vec<char>, Vec<usize>) = if case_sensitive {
        let map: Vec<usize> = (0..text_chars.len()).collect();
        (text_chars.clone(), map)
    } else {
        let mut norm = Vec::with_capacity(text_chars.len());
        let mut map = Vec::with_capacity(text_chars.len());
        for (orig_idx, ch) in text_chars.iter().enumerate() {
            for lc in ch.to_lowercase() {
                norm.push(lc);
                map.push(orig_idx);
            }
        }
        (norm, map)
    };

    // Locate starting index in `haystack` corresponding to `find_after_char`.
    let norm_start_floor = norm_to_orig
        .iter()
        .position(|&orig| orig >= find_after_char)
        .unwrap_or(haystack.len());

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut unique_subs: Vec<Vec<char>> = Vec::new();
    for raw in substrings {
        if raw.is_empty() {
            continue;
        }
        let key = if case_sensitive {
            raw.clone()
        } else {
            raw.to_lowercase()
        };
        if seen.insert(key.clone()) {
            unique_subs.push(key.chars().collect());
        }
    }

    let mut offsets = Vec::new();
    for needle in unique_subs {
        if needle.is_empty() || needle.len() > haystack.len() {
            continue;
        }
        let mut search_from = norm_start_floor;
        while search_from + needle.len() <= haystack.len() {
            let mut found_pos: Option<usize> = None;
            for pos in search_from..=(haystack.len() - needle.len()) {
                if haystack[pos..pos + needle.len()] == needle[..] {
                    found_pos = Some(pos);
                    break;
                }
            }
            let Some(pos) = found_pos else {
                break;
            };
            let orig_start = norm_to_orig[pos];
            let last_norm_idx = pos + needle.len() - 1;
            let orig_end = norm_to_orig[last_norm_idx] + 1;
            offsets.push((orig_start, orig_end));
            if single_match {
                break;
            }
            search_from = pos + needle.len();
        }
    }

    offsets
}

/// Filter non-CoT few-shot examples against configured labels (`spacy.LabelCheck.v1`).
///
/// Emits a `tracing::warn!` diagnostic when undeclared labels are encountered, strips undeclared
/// labels from each example's `entities` map, and drops examples left with no valid labels.
#[must_use]
pub fn check_label_consistency(
    examples: &[FewShotExample],
    label_map: &BTreeMap<String, String>,
    normalizer: &NormalizerKind,
) -> Vec<FewShotExample> {
    if examples.is_empty() || label_map.is_empty() {
        return examples.to_vec();
    }

    let mut unspecified: BTreeSet<String> = BTreeSet::new();
    for ex in examples {
        if let Some(ExtValue::Map(entities)) = ex.get("entities") {
            for raw_label in entities.keys() {
                let norm = normalizer.normalize(raw_label);
                if !label_map.contains_key(&norm) {
                    unspecified.insert(raw_label.clone());
                }
            }
        }
    }

    if !unspecified.is_empty() {
        let missing_list: Vec<&str> = unspecified.iter().map(String::as_str).collect();
        warn_llm(
            "label_check",
            &format!(
                "few-shot examples contain undeclared labels that will be filtered out: {}",
                missing_list.join(", ")
            ),
        );
    }

    let mut filtered = Vec::new();
    for ex in examples {
        let Some(ExtValue::Map(entities)) = ex.get("entities") else {
            continue;
        };
        let mut kept_entities = BTreeMap::new();
        for (raw_label, substrings) in entities {
            let norm = normalizer.normalize(raw_label);
            if label_map.contains_key(&norm) {
                kept_entities.insert(raw_label.clone(), substrings.clone());
            }
        }
        if !kept_entities.is_empty() {
            let mut next = ex.clone();
            next.fields
                .insert(String::from("entities"), ExtValue::Map(kept_entities));
            filtered.push(next);
        }
    }
    filtered
}

/// Filter CoT few-shot examples against configured labels (`spacy.LabelCheckCoT.v1`).
///
/// Emits warnings when multiple distinct negative labels appear or when positive spans use
/// undeclared labels, strips undeclared positive spans, and drops examples with zero spans left.
#[must_use]
pub fn check_label_consistency_cot(
    examples: &[FewShotExample],
    label_map: &BTreeMap<String, String>,
    normalizer: &NormalizerKind,
) -> Vec<FewShotExample> {
    if examples.is_empty() || label_map.is_empty() {
        return examples.to_vec();
    }

    let mut null_labels: BTreeSet<String> = BTreeSet::new();
    let mut unspecified: BTreeSet<String> = BTreeSet::new();

    for ex in examples {
        if let Some(ExtValue::Array(spans)) = ex.get("spans") {
            for span_val in spans {
                if let Ok(sr) = SpanReason::from_ext_value(span_val) {
                    let norm = normalizer.normalize(&sr.label);
                    if !sr.is_entity {
                        null_labels.insert(norm);
                    } else if !label_map.contains_key(&norm) {
                        unspecified.insert(sr.label);
                    }
                }
            }
        }
    }

    if null_labels.len() > 1 {
        let list: Vec<&str> = null_labels.iter().map(String::as_str).collect();
        warn_llm(
            "label_check_cot",
            &format!(
                "CoT negative examples contain multiple negative labels: {}",
                list.join(", ")
            ),
        );
    }

    if !unspecified.is_empty() {
        let list: Vec<&str> = unspecified.iter().map(String::as_str).collect();
        warn_llm(
            "label_check_cot",
            &format!(
                "CoT few-shot examples contain undeclared positive labels that will be filtered out: {}",
                list.join(", ")
            ),
        );
    }

    let mut filtered = Vec::new();
    for ex in examples {
        let Some(ExtValue::Array(spans)) = ex.get("spans") else {
            continue;
        };
        let mut kept_spans = Vec::new();
        for span_val in spans {
            if let Ok(sr) = SpanReason::from_ext_value(span_val) {
                let norm = normalizer.normalize(&sr.label);
                if !sr.is_entity || label_map.contains_key(&norm) {
                    kept_spans.push(span_val.clone());
                }
            }
        }
        if !kept_spans.is_empty() {
            let mut next = ex.clone();
            next.fields
                .insert(String::from("spans"), ExtValue::Array(kept_spans));
            filtered.push(next);
        }
    }
    filtered
}

/// Resolved token-index span `(start_tok, end_tok, canonical_label)` extracted from an LLM response.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExtractedSpan {
    /// Inclusive start token index in the target [`Doc`].
    pub start: usize,
    /// Exclusive end token index in the target [`Doc`].
    pub end: usize,
    /// Canonical registered label string.
    pub label: String,
}

/// Compositional span-extraction core shared by [`crate::tasks::ner::NerTask`] and
/// [`crate::tasks::spancat::SpanCatTask`] (`DQ-331`).
#[derive(Debug, Clone)]
pub struct SpanTaskCore {
    /// Underlying labelled task core (template, examples, sharding, normalizer, labels, cfg).
    pub labelled: LabelledTaskCore,
    /// Character-to-token alignment policy (`"strict"`, `"contract"`, `"expand"`).
    pub alignment_mode: AlignmentMode,
    /// Whether substring matching is case-sensitive.
    pub case_sensitive_matching: bool,
    /// Whether non-CoT substring matching stops after the first match per phrase.
    pub single_match: bool,
    /// Whether overlapping spans are permitted (`false` for NER, `true` for SpanCat).
    pub allow_overlap: bool,
    /// Standard (`v1`/`v2`) vs Chain-of-Thought (`v3`) parsing mode.
    pub parsing_mode: SpanParsingMode,
    /// Optional task-level description injected into `v3` templates.
    pub description: Option<String>,
    /// Label-consistency checker strategy applied to few-shot examples.
    pub label_check: SpanLabelCheckKind,
}

impl SpanTaskCore {
    /// Construct a new [`SpanTaskCore`], applying label-consistency filtering to initial few-shot
    /// examples and synchronizing all span configuration keys into `labelled.core.cfg`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mut labelled: LabelledTaskCore,
        alignment_mode: AlignmentMode,
        case_sensitive_matching: bool,
        single_match: bool,
        allow_overlap: bool,
        parsing_mode: SpanParsingMode,
        description: Option<String>,
        label_check: SpanLabelCheckKind,
    ) -> Self {
        if !labelled.core.examples.is_empty() && !labelled.label_map().is_empty() {
            let checked = match label_check {
                SpanLabelCheckKind::Standard => check_label_consistency(
                    &labelled.core.examples,
                    labelled.label_map(),
                    &labelled.core.normalizer,
                ),
                SpanLabelCheckKind::ChainOfThought => check_label_consistency_cot(
                    &labelled.core.examples,
                    labelled.label_map(),
                    &labelled.core.normalizer,
                ),
            };
            labelled.core.examples = checked;
        }

        let mut this = Self {
            labelled,
            alignment_mode,
            case_sensitive_matching,
            single_match,
            allow_overlap,
            parsing_mode,
            description,
            label_check,
        };
        this.sync_cfg();
        this
    }

    /// Synchronize span-specific configuration fields into `labelled.core.cfg`.
    pub fn sync_cfg(&mut self) {
        self.labelled.core.cfg.insert(
            "alignment_mode",
            ConfigValue::String(alignment_mode_str(self.alignment_mode).to_string()),
        );
        self.labelled.core.cfg.insert(
            "case_sensitive_matching",
            ConfigValue::Bool(self.case_sensitive_matching),
        );
        self.labelled
            .core
            .cfg
            .insert("single_match", ConfigValue::Bool(self.single_match));
        self.labelled
            .core
            .cfg
            .insert("allow_overlap", ConfigValue::Bool(self.allow_overlap));
        self.labelled.core.cfg.insert(
            "parsing_mode",
            ConfigValue::String(self.parsing_mode.as_str().to_string()),
        );
        match &self.description {
            Some(desc) => {
                self.labelled
                    .core
                    .cfg
                    .insert("description", ConfigValue::String(desc.clone()));
            }
            None => {
                self.labelled
                    .core
                    .cfg
                    .insert("description", ConfigValue::Null);
            }
        }
    }

    /// Restore span-specific configuration fields and labels from `labelled.core.cfg` after
    /// deserialization.
    pub fn sync_from_cfg(&mut self) -> Result<()> {
        self.labelled.sync_from_cfg()?;
        if let Some(ConfigValue::String(mode)) = self.labelled.core.cfg.get("alignment_mode") {
            self.alignment_mode = parse_alignment_mode(mode)?;
        }
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("case_sensitive_matching") {
            self.case_sensitive_matching = *v;
        }
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("single_match") {
            self.single_match = *v;
        }
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("allow_overlap") {
            self.allow_overlap = *v;
        }
        if let Some(ConfigValue::String(pm)) = self.labelled.core.cfg.get("parsing_mode") {
            self.parsing_mode = SpanParsingMode::parse(pm)?;
            self.label_check = match self.parsing_mode {
                SpanParsingMode::Standard => SpanLabelCheckKind::Standard,
                SpanParsingMode::ChainOfThought => SpanLabelCheckKind::ChainOfThought,
            };
        }
        match self.labelled.core.cfg.get("description") {
            Some(ConfigValue::String(desc)) => self.description = Some(desc.clone()),
            Some(ConfigValue::Null) => self.description = None,
            _ => {}
        }
        Ok(())
    }

    /// Re-run the configured label consistency checker on `labelled.core.examples`.
    pub fn run_label_check(&mut self) {
        if self.labelled.core.examples.is_empty() || self.labelled.label_map().is_empty() {
            return;
        }
        let checked = match self.label_check {
            SpanLabelCheckKind::Standard => check_label_consistency(
                &self.labelled.core.examples,
                self.labelled.label_map(),
                &self.labelled.core.normalizer,
            ),
            SpanLabelCheckKind::ChainOfThought => check_label_consistency_cot(
                &self.labelled.core.examples,
                self.labelled.label_map(),
                &self.labelled.core.normalizer,
            ),
        };
        self.labelled.core.examples = checked;
    }

    /// Generate shard prompts for `docs`, explicitly populating all template variables required
    /// by `ner.v1~v3.jinja` and `spancat.v1~v3.jinja` under `UndefinedPolicy::Strict`.
    pub fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        let labels_val = ExtValue::Array(
            self.labelled
                .labels()
                .into_iter()
                .map(ExtValue::String)
                .collect(),
        );
        let defs_val = ExtValue::Map(
            self.labelled
                .label_definitions()
                .iter()
                .map(|(k, v)| (k.clone(), ExtValue::String(v.clone())))
                .collect(),
        );
        let desc_val = match &self.description {
            Some(desc) => ExtValue::String(desc.clone()),
            None => ExtValue::String(String::new()),
        };
        let examples_val = ExtValue::Array(
            self.labelled
                .core
                .examples
                .iter()
                .map(FewShotExample::to_ext_value)
                .collect(),
        );
        let allow_overlap = self.allow_overlap;

        self.labelled
            .core
            .generate_prompts_with_data(docs, context_length, move |_, _, _, _, _| {
                let mut ctx = TemplateContext::new();
                ctx.insert(String::from("labels"), labels_val.clone());
                ctx.insert(String::from("label_definitions"), defs_val.clone());
                ctx.insert(String::from("description"), desc_val.clone());
                ctx.insert(String::from("examples"), examples_val.clone());
                ctx.insert(String::from("allow_overlap"), ExtValue::Bool(allow_overlap));
                Ok(ctx)
            })
    }

    /// Parse a single shard response string into token-index [`ExtractedSpan`] records on `doc`.
    ///
    /// Malformed lines, unregistered labels, unmatched substrings, and failed `char_span`
    /// alignments emit `tracing::warn!` via `spacy_llm::diag` and are safely skipped.
    pub fn extract_shard_spans(
        &self,
        doc: &Doc,
        shard: ShardSpan,
        response: &str,
    ) -> Result<Vec<ExtractedSpan>> {
        if doc.is_empty() || shard.is_empty() || response.trim().is_empty() {
            return Ok(Vec::new());
        }
        let Some(first_tok) = doc.get(shard.start) else {
            return Err(invalid_input_err(format!(
                "shard start {} out of bounds for Doc of length {}",
                shard.start,
                doc.len()
            )));
        };
        let shard_char_offset = first_tok.idx();
        let text = shard_text(doc, shard)?;

        match self.parsing_mode {
            SpanParsingMode::Standard => {
                self.extract_standard_spans(doc, shard, shard_char_offset, &text, response)
            }
            SpanParsingMode::ChainOfThought => {
                self.extract_cot_spans(doc, shard, shard_char_offset, &text, response)
            }
        }
    }

    fn extract_standard_spans(
        &self,
        doc: &Doc,
        shard: ShardSpan,
        shard_char_offset: usize,
        shard_str: &str,
        response: &str,
    ) -> Result<Vec<ExtractedSpan>> {
        let mut extracted = Vec::new();
        for raw_line in response.trim().lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((raw_label, raw_phrases)) = line.split_once(':') else {
                warn_llm(
                    "span_parser",
                    &format!("skipping malformed span line without ':' delimiter: {line}"),
                );
                continue;
            };
            let Some(canonical_label) = self.labelled.match_label(raw_label) else {
                warn_llm(
                    "span_parser",
                    &format!("skipping unregistered span label '{}'", raw_label.trim()),
                );
                continue;
            };
            let phrases_trimmed = raw_phrases.trim();
            if phrases_trimmed.is_empty() {
                continue;
            }
            let phrases: Vec<String> = phrases_trimmed
                .split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect();

            for phrase in &phrases {
                let offsets = find_substrings_char_offsets(
                    shard_str,
                    std::slice::from_ref(phrase),
                    self.case_sensitive_matching,
                    self.single_match,
                    0,
                );
                if offsets.is_empty() {
                    warn_llm(
                        "span_parser",
                        &format!(
                            "skipping unmatched span phrase '{phrase}' for label '{canonical_label}'"
                        ),
                    );
                    continue;
                }
                for (rel_start, rel_end) in offsets {
                    let abs_start = shard_char_offset + rel_start;
                    let abs_end = shard_char_offset + rel_end;
                    match doc.char_span(abs_start, abs_end, self.alignment_mode)? {
                        Some(sp) if sp.start() >= shard.start && sp.end() <= shard.end => {
                            extracted.push(ExtractedSpan {
                                start: sp.start(),
                                end: sp.end(),
                                label: canonical_label.to_string(),
                            });
                        }
                        _ => {
                            warn_llm(
                                "span_parser",
                                &format!(
                                    "skipping unaligned span '{phrase}' [{abs_start}..{abs_end}) for label '{canonical_label}'"
                                ),
                            );
                        }
                    }
                }
            }
        }
        Ok(extracted)
    }

    fn extract_cot_spans(
        &self,
        doc: &Doc,
        shard: ShardSpan,
        shard_char_offset: usize,
        shard_str: &str,
        response: &str,
    ) -> Result<Vec<ExtractedSpan>> {
        let mut reasons = Vec::new();
        for raw_line in response.trim().lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let sr = match SpanReason::parse_line(line, "|") {
                Ok(parsed) => parsed,
                Err(err) => {
                    warn_llm(
                        "span_parser_cot",
                        &format!("skipping malformed CoT line: {err}"),
                    );
                    continue;
                }
            };
            if !sr.is_entity {
                continue;
            }
            let Some(canonical_label) = self.labelled.match_label(&sr.label) else {
                warn_llm(
                    "span_parser_cot",
                    &format!("skipping unregistered CoT span label '{}'", sr.label),
                );
                continue;
            };
            reasons.push(SpanReason {
                text: sr.text,
                is_entity: true,
                label: canonical_label.to_string(),
                reason: sr.reason,
            });
        }

        let mut extracted: BTreeSet<ExtractedSpan> = BTreeSet::new();
        let mut find_after_char = 0usize;
        let mut prev_span: Option<(usize, usize, String)> = None;
        let mut idx = 0usize;

        while idx < reasons.len() {
            let sr = &reasons[idx];
            let offsets = find_substrings_char_offsets(
                shard_str,
                std::slice::from_ref(&sr.text),
                self.case_sensitive_matching,
                true,
                find_after_char,
            );
            let Some(&(rel_start, rel_end)) = offsets.first() else {
                warn_llm(
                    "span_parser_cot",
                    &format!(
                        "skipping unmatched CoT span '{}' (after char {find_after_char})",
                        sr.text
                    ),
                );
                idx += 1;
                continue;
            };

            let abs_start = shard_char_offset + rel_start;
            let abs_end = shard_char_offset + rel_end;
            let Some(sp) = doc.char_span(abs_start, abs_end, self.alignment_mode)? else {
                warn_llm(
                    "span_parser_cot",
                    &format!(
                        "skipping unaligned CoT span '{}' [{abs_start}..{abs_end})",
                        sr.text
                    ),
                );
                idx += 1;
                continue;
            };

            if sp.start() < shard.start || sp.end() > shard.end {
                warn_llm(
                    "span_parser_cot",
                    &format!("skipping CoT span '{}' outside shard bounds", sr.text),
                );
                idx += 1;
                continue;
            }

            let candidate_key = (sp.start(), sp.end(), sr.label.clone());
            if prev_span.as_ref() == Some(&candidate_key) {
                let next_after = sp.end_char().saturating_sub(shard_char_offset);
                if next_after <= find_after_char {
                    idx += 1;
                } else {
                    find_after_char = next_after;
                }
                continue;
            }

            extracted.insert(ExtractedSpan {
                start: sp.start(),
                end: sp.end(),
                label: sr.label.clone(),
            });
            find_after_char = if self.allow_overlap {
                sp.start_char().saturating_sub(shard_char_offset)
            } else {
                sp.end_char().saturating_sub(shard_char_offset)
            };
            prev_span = Some(candidate_key);
            idx += 1;
        }

        Ok(extracted.into_iter().collect())
    }

    /// Serialize this span core deterministically, honoring `exclude` keys `"cfg"`, `"template"`,
    /// and `"examples"`.
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.labelled.core.to_bytes(exclude)
    }

    /// Deserialize this span core deterministically and synchronize span settings and labels.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_bytes(bytes, exclude)?;
        self.sync_from_cfg()
    }

    /// Persist this span core to disk, honoring `exclude` keys.
    pub fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.to_disk(path, exclude)
    }

    /// Load this span core from disk and synchronize span settings and labels.
    #[allow(clippy::wrong_self_convention)]
    pub fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_disk(path, exclude)?;
        self.sync_from_cfg()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tasks::builtin_task::BuiltinTaskCore;
    use crate::tasks::sharding::ShardMapperKind;
    use crate::templates::{DEFAULT_NER_TEMPLATE_V1, PromptTemplate};
    use crate::ty::TaskResponseParser;
    use spacy_core::vocab::Vocab;
    use spacy_infra::config::ConfigSection;
    use std::sync::Arc;

    #[test]
    fn span_reason_parse_and_label_checks_handle_valid_and_invalid_inputs() {
        let parsed = SpanReason::parse_line(
            "1. Golden State Warriors | True | ORG | basketball team",
            "|",
        )
        .unwrap();
        assert_eq!(parsed.text, "Golden State Warriors");
        assert!(parsed.is_entity);
        assert_eq!(parsed.label, "ORG");
        assert_eq!(
            parsed.format_line("|"),
            "Golden State Warriors | True | ORG | basketball team"
        );
        assert!(SpanReason::parse_line("malformed line", "|").is_err());

        let offsets =
            find_substrings_char_offsets("Café in café!", &[String::from("café")], false, false, 0);
        assert_eq!(offsets, vec![(0, 4), (8, 12)]);

        let core = BuiltinTaskCore::new(
            PromptTemplate::from_str(DEFAULT_NER_TEMPLATE_V1).unwrap(),
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin("spacy.NER.v1"),
            ConfigSection::new(),
        );
        let labelled =
            LabelledTaskCore::new(core, vec![String::from("ORG")], BTreeMap::new()).unwrap();
        let mut ents = BTreeMap::new();
        ents.insert(
            String::from("ORG"),
            ExtValue::Array(vec![ExtValue::String(String::from("Acme"))]),
        );
        ents.insert(
            String::from("UNKNOWN"),
            ExtValue::Array(vec![ExtValue::String(String::from("Foo"))]),
        );
        let ex = FewShotExample::new()
            .with_field("text", ExtValue::String(String::from("Acme and Foo")))
            .with_field("entities", ExtValue::Map(ents));
        let checked =
            check_label_consistency(&[ex], labelled.label_map(), &labelled.core.normalizer);
        assert_eq!(checked.len(), 1);
        let ExtValue::Map(ref kept) = checked[0].fields["entities"] else {
            panic!("expected entities map");
        };
        assert!(kept.contains_key("ORG"));
        assert!(!kept.contains_key("UNKNOWN"));

        let vocab = Arc::new(Vocab::new());
        let doc = Doc::from_words(vocab, &["Acme", "visited", "Paris"], None).unwrap();
        let span_core = SpanTaskCore::new(
            labelled,
            AlignmentMode::Contract,
            false,
            false,
            false,
            SpanParsingMode::Standard,
            None,
            SpanLabelCheckKind::Standard,
        );
        let spans = span_core
            .extract_shard_spans(
                &doc,
                ShardSpan::new(0, doc.len()),
                "ORG: Acme\nBAD_LINE\nUNKNOWN: Paris",
            )
            .unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[0].end, 1);
        assert_eq!(spans[0].label, "ORG");
    }
}
