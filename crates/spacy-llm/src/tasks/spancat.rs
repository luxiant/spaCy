//! Span categorization LLM task (`spacy.SpanCat.v1`–`v3`, `spacy.SpanCatShardReducer.v1`)
//! composing [`SpanTaskCore`], overlapping [`SpanGroup`] storage, strict non-empty `spans_key`
//! validation, and `spacy_training::scorer::score_spans` (`DQ-333`, `DQ-335`, `DQ-340`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::{AlignmentMode, Doc};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_spans};

use crate::error::invalid_input_err;
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
use crate::tasks::sharding::ShardMapperKind;
use crate::tasks::span::{
    ExtractedSpan, SpanLabelCheckKind, SpanParsingMode, SpanReason, SpanTaskCore,
};
use crate::templates::{
    DEFAULT_SPANCAT_TEMPLATE_V1, DEFAULT_SPANCAT_TEMPLATE_V2, DEFAULT_SPANCAT_TEMPLATE_V3,
    PromptTemplate,
};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-333 — Implement SpanCatTask (spacy.SpanCat.v1~v3) composing SpanTaskCore, rejecting empty/whitespace spans_key with InvalidInput, storing overlapping spans in SpanGroup, and providing SpanCatShardReducer.v1.
// DD:DQ-340 — Connect SpanCatTask::score to spacy_training::scorer::score_spans (spans_{key}_p/r/f/per_type).

/// Canonical `@llm_tasks` identifier for `spacy.SpanCat.v1`.
pub const SPANCAT_TASK_V1: &str = "spacy.SpanCat.v1";
/// Canonical `@llm_tasks` identifier for `spacy.SpanCat.v2`.
pub const SPANCAT_TASK_V2: &str = "spacy.SpanCat.v2";
/// Canonical `@llm_tasks` identifier for `spacy.SpanCat.v3` (Chain-of-Thought).
pub const SPANCAT_TASK_V3: &str = "spacy.SpanCat.v3";
/// Canonical `@llm_misc` identifier for [`SpanCatShardReducer`].
pub const SPANCAT_SHARD_REDUCER_NAME: &str = "spacy.SpanCatShardReducer.v1";
/// Default `Doc.spans` key matching upstream `spacy.SpanCat` (`"sc"`).
pub const DEFAULT_SPANS_KEY: &str = "sc";

/// Validate that `spans_key` is neither empty nor whitespace-only (`DQ-333`).
pub fn validate_spans_key(spans_key: &str) -> Result<()> {
    if spans_key.trim().is_empty() {
        return Err(invalid_input_err(
            "SpanCatTask spans_key must not be empty or whitespace-only",
        ));
    }
    Ok(())
}

/// Version variant of [`SpanCatTask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanCatVersion {
    /// Zero/few-shot `spacy.SpanCat.v1`.
    V1,
    /// Label-definition-aware `spacy.SpanCat.v2`.
    V2,
    /// Chain-of-Thought `spacy.SpanCat.v3`.
    V3,
}

impl SpanCatVersion {
    /// Return the canonical `@llm_tasks` registry identifier.
    #[must_use]
    pub const fn task_name(self) -> &'static str {
        match self {
            Self::V1 => SPANCAT_TASK_V1,
            Self::V2 => SPANCAT_TASK_V2,
            Self::V3 => SPANCAT_TASK_V3,
        }
    }

    /// Return the default verbatim embedded `.jinja` template source for this version.
    #[must_use]
    pub const fn default_template(self) -> &'static str {
        match self {
            Self::V1 => DEFAULT_SPANCAT_TEMPLATE_V1,
            Self::V2 => DEFAULT_SPANCAT_TEMPLATE_V2,
            Self::V3 => DEFAULT_SPANCAT_TEMPLATE_V3,
        }
    }

    /// Return the default [`SpanParsingMode`] for this version.
    #[must_use]
    pub const fn parsing_mode(self) -> SpanParsingMode {
        match self {
            Self::V1 | Self::V2 => SpanParsingMode::Standard,
            Self::V3 => SpanParsingMode::ChainOfThought,
        }
    }
}

fn apply_spancat_spans(doc: &mut Doc, spans_key: &str, extracted: &[ExtractedSpan]) -> Result<()> {
    if doc.is_empty() {
        doc.set_span_group(spans_key, SpanGroup::new(spans_key))?;
        return Ok(());
    }
    let mut sorted = extracted.to_vec();
    sorted.sort();
    sorted.dedup();

    let mut records = Vec::with_capacity(sorted.len());
    for item in &sorted {
        if item.start < item.end && item.end <= doc.len() {
            let label_hash = doc.vocab().strings().add(&item.label)?;
            records.push(SpanRecord::with_label(item.start, item.end, label_hash));
        }
    }
    let group = SpanGroup::with_spans(spans_key, records);
    doc.set_span_group(spans_key, group)
}

/// Shard reducer for [`SpanCatTask`] (`spacy.SpanCatShardReducer.v1`).
#[derive(Debug, Clone, Default)]
pub struct SpanCatShardReducer;

impl SpanCatShardReducer {
    /// Construct a new [`SpanCatShardReducer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ShardReducer for SpanCatShardReducer {
    fn name(&self) -> &str {
        SPANCAT_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        _doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "SpanCatShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        Ok(())
    }
}

/// Standard overlapping span categorization LLM task supporting `spacy.SpanCat.v1`,
/// `spacy.SpanCat.v2`, and `spacy.SpanCat.v3` (`DQ-333`).
pub struct SpanCatTask {
    version: SpanCatVersion,
    spans_key: String,
    span_core: SpanTaskCore,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for SpanCatTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpanCatTask")
            .field("version", &self.version)
            .field("spans_key", &self.spans_key)
            .field("span_core", &self.span_core)
            .finish_non_exhaustive()
    }
}

impl SpanCatTask {
    /// Construct a [`SpanCatTask`] with default template, `"sc"` spans key, `"contract"`
    /// alignment, and default sharding/normalizer.
    pub fn new_default(
        version: SpanCatVersion,
        labels: impl IntoIterator<Item = String>,
    ) -> Result<Self> {
        let template = PromptTemplate::from_str(version.default_template())?;
        Self::new(
            version,
            template,
            labels,
            BTreeMap::new(),
            Vec::new(),
            ShardMapperKind::default(),
            NormalizerKind::default(),
            TaskResponseParser::builtin(version.task_name()),
            AlignmentMode::Contract,
            false,
            false,
            DEFAULT_SPANS_KEY,
            None,
        )
    }

    /// Construct a customized [`SpanCatTask`], rejecting empty or whitespace-only `spans_key`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version: SpanCatVersion,
        template: PromptTemplate,
        labels: impl IntoIterator<Item = String>,
        label_definitions: BTreeMap<String, String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
        alignment_mode: AlignmentMode,
        case_sensitive_matching: bool,
        single_match: bool,
        spans_key: impl Into<String>,
        description: Option<String>,
    ) -> Result<Self> {
        let spans_key = spans_key.into();
        validate_spans_key(&spans_key)?;
        let mut cfg = ConfigSection::new();
        cfg.insert("spans_key", ConfigValue::String(spans_key.clone()));

        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            cfg,
        );
        let labelled = LabelledTaskCore::new(core, labels, label_definitions)?;
        let parsing_mode = version.parsing_mode();
        let label_check = match parsing_mode {
            SpanParsingMode::Standard => SpanLabelCheckKind::Standard,
            SpanParsingMode::ChainOfThought => SpanLabelCheckKind::ChainOfThought,
        };
        let eff_single_match = match version {
            SpanCatVersion::V3 => false,
            SpanCatVersion::V1 | SpanCatVersion::V2 => single_match,
        };
        let mut span_core = SpanTaskCore::new(
            labelled,
            alignment_mode,
            case_sensitive_matching,
            eff_single_match,
            true,
            parsing_mode,
            description,
            label_check,
        );
        span_core
            .labelled
            .core
            .cfg
            .insert("spans_key", ConfigValue::String(spans_key.clone()));

        Ok(Self {
            version,
            spans_key,
            span_core,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] invoked after built-in overlapping shard span merging.
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the [`SpanCatVersion`] of this task.
    #[must_use]
    pub const fn version(&self) -> SpanCatVersion {
        self.version
    }

    /// Return the target `Doc.spans` key (default `"sc"`).
    #[must_use]
    pub fn spans_key(&self) -> &str {
        &self.spans_key
    }

    /// Borrow the underlying [`SpanTaskCore`].
    #[must_use]
    pub fn span_core(&self) -> &SpanTaskCore {
        &self.span_core
    }

    /// Mutably borrow the underlying [`SpanTaskCore`].
    pub fn span_core_mut(&mut self) -> &mut SpanTaskCore {
        &mut self.span_core
    }

    fn sync_spans_key_from_cfg(&mut self) -> Result<()> {
        if let Some(ConfigValue::String(key)) = self.span_core.labelled.core.cfg.get("spans_key") {
            validate_spans_key(key)?;
            self.spans_key = key.clone();
        }
        Ok(())
    }
}

impl LlmTask for SpanCatTask {
    fn name(&self) -> &str {
        self.version.task_name()
    }

    fn assigns(&self) -> Vec<String> {
        vec![String::from("doc.spans")]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.span_core.labelled.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.span_core
            .labelled
            .core
            .cache_fingerprint(self.version.task_name())
    }

    fn labels(&self) -> Vec<String> {
        self.span_core.labelled.labels()
    }

    fn add_label(&mut self, label: &str, label_definition: Option<&str>) -> Result<usize> {
        self.span_core.labelled.add_label(label, label_definition)
    }

    fn generate_prompts(
        &self,
        docs: &[Doc],
        context_length: Option<usize>,
    ) -> Result<Vec<DocPrompts>> {
        self.span_core.generate_prompts(docs, context_length)
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        let parsed = self
            .span_core
            .labelled
            .core
            .parse_and_validate_responses(docs, shards, responses)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            if doc.is_empty() {
                doc.set_span_group(&self.spans_key, SpanGroup::new(&self.spans_key))?;
                continue;
            }
            let mut merged_spans = Vec::new();
            for (&shard, resp) in doc_shards.iter().zip(doc_resps.iter()) {
                let shard_spans = self.span_core.extract_shard_spans(doc, shard, resp)?;
                merged_spans.extend(shard_spans);
            }
            apply_spancat_spans(doc, &self.spans_key, &merged_spans)?;
            if let Some(ref custom) = self.shard_reducer {
                custom.reduce(doc, doc_shards, doc_resps)?;
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        for eg in examples {
            if let Some(spans) = eg.reference.spans_for(&self.spans_key)? {
                for sp in spans {
                    let lbl = sp.label_()?.to_string();
                    if !lbl.trim().is_empty() {
                        let _added = self.span_core.labelled.add_label(&lbl, None)?;
                    }
                }
            }
        }

        for eg in examples {
            let take_more = n_prompt_examples < 0
                || (self.span_core.labelled.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            let Some(spans) = eg.reference.spans_for(&self.spans_key)? else {
                continue;
            };
            if spans.is_empty() {
                continue;
            }
            match self.span_core.parsing_mode {
                SpanParsingMode::Standard => {
                    let mut by_label: BTreeMap<String, Vec<ExtValue>> = BTreeMap::new();
                    for sp in spans {
                        let lbl = sp.label_()?.to_string();
                        by_label
                            .entry(lbl)
                            .or_default()
                            .push(ExtValue::String(sp.text().to_string()));
                    }
                    let ent_map = by_label
                        .into_iter()
                        .map(|(k, v)| (k, ExtValue::Array(v)))
                        .collect();
                    let fewshot = FewShotExample::new()
                        .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                        .with_field("entities", ExtValue::Map(ent_map));
                    self.span_core.labelled.core.examples.push(fewshot);
                }
                SpanParsingMode::ChainOfThought => {
                    let mut span_vals = Vec::with_capacity(spans.len());
                    for sp in spans {
                        let lbl = sp.label_()?.to_string();
                        let sr =
                            SpanReason::new(sp.text(), true, lbl.clone(), format!("is a {lbl}"));
                        span_vals.push(sr.to_ext_value());
                    }
                    let fewshot = FewShotExample::new()
                        .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                        .with_field("spans", ExtValue::Array(span_vals));
                    self.span_core.labelled.core.examples.push(fewshot);
                }
            }
        }
        self.span_core.run_label_check();
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let attr = format!("spans_{}", self.spans_key);
        score_spans(examples, &attr, Some(&self.spans_key), true, true)
    }

    fn is_serializable(&self) -> bool {
        self.span_core.labelled.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.span_core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.span_core.from_bytes(bytes, exclude)?;
        self.sync_spans_key_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.span_core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.span_core.from_disk(path, exclude)?;
        self.sync_spans_key_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
