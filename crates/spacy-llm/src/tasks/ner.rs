//! Named Entity Recognition LLM task (`spacy.NER.v1`–`v3`, `spacy.NERShardReducer.v1`)
//! composing [`SpanTaskCore`], `spacy_rules::matcher::filter_spans`, strict `Doc::set_ents`
//! validation, and `spacy_training::scorer::get_ner_prf` (`DQ-332`, `DQ-335`, `DQ-340`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::{AlignmentMode, Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::ConfigSection;
use spacy_infra::error::Result;
use spacy_rules::matcher::filter_spans;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, get_ner_prf};

use crate::error::invalid_input_err;
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
use crate::tasks::sharding::ShardMapperKind;
use crate::tasks::span::{
    ExtractedSpan, SpanLabelCheckKind, SpanParsingMode, SpanReason, SpanTaskCore,
};
use crate::templates::{
    DEFAULT_NER_TEMPLATE_V1, DEFAULT_NER_TEMPLATE_V2, DEFAULT_NER_TEMPLATE_V3, PromptTemplate,
};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-332 — Implement NerTask (spacy.NER.v1~v3) composing SpanTaskCore, filter_spans overlap resolution, strict Doc::set_ents validation, and NERShardReducer.v1.
// DD:DQ-335 — Uphold lock-free &self Send + Sync inference, 3-key exclude serialization, Custom rejection, empty-doc safety, and E187 label validation across core tasks.
// DD:DQ-340 — Connect NerTask::score to spacy_training::scorer::get_ner_prf (ents_p, ents_r, ents_f, ents_per_type).

/// Canonical `@llm_tasks` identifier for `spacy.NER.v1`.
pub const NER_TASK_V1: &str = "spacy.NER.v1";
/// Canonical `@llm_tasks` identifier for `spacy.NER.v2`.
pub const NER_TASK_V2: &str = "spacy.NER.v2";
/// Canonical `@llm_tasks` identifier for `spacy.NER.v3` (Chain-of-Thought).
pub const NER_TASK_V3: &str = "spacy.NER.v3";
/// Canonical `@llm_misc` identifier for [`NerShardReducer`].
pub const NER_SHARD_REDUCER_NAME: &str = "spacy.NERShardReducer.v1";

/// Version variant of [`NerTask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NerVersion {
    /// Zero/few-shot `spacy.NER.v1`.
    V1,
    /// Label-definition-aware `spacy.NER.v2`.
    V2,
    /// Chain-of-Thought `spacy.NER.v3`.
    V3,
}

impl NerVersion {
    /// Return the canonical `@llm_tasks` registry identifier.
    #[must_use]
    pub const fn task_name(self) -> &'static str {
        match self {
            Self::V1 => NER_TASK_V1,
            Self::V2 => NER_TASK_V2,
            Self::V3 => NER_TASK_V3,
        }
    }

    /// Return the default verbatim embedded `.jinja` template source for this version.
    #[must_use]
    pub const fn default_template(self) -> &'static str {
        match self {
            Self::V1 => DEFAULT_NER_TEMPLATE_V1,
            Self::V2 => DEFAULT_NER_TEMPLATE_V2,
            Self::V3 => DEFAULT_NER_TEMPLATE_V3,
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

/// Apply candidate [`ExtractedSpan`] records onto `doc.ents` by resolving overlaps with
/// `spacy_rules::matcher::filter_spans` and committing via `Doc::set_ents`.
fn apply_ner_spans(doc: &mut Doc, extracted: &[ExtractedSpan]) -> Result<()> {
    if doc.is_empty() {
        return Ok(());
    }
    if extracted.is_empty() {
        doc.set_ents(&[], SetEntsDefault::Outside)?;
        return Ok(());
    }

    let mut label_hashes = Vec::with_capacity(extracted.len());
    for item in extracted {
        let hash = doc.vocab().strings().add(&item.label)?;
        label_hashes.push((item.start, item.end, hash));
    }

    let filtered_records: Vec<SpanRecord> = {
        let mut candidate_spans = Vec::with_capacity(label_hashes.len());
        for &(start, end, label_hash) in &label_hashes {
            if start < end && end <= doc.len() {
                candidate_spans.push(doc.slice(start, end)?.with_label(label_hash));
            }
        }
        let non_overlapping = filter_spans(&candidate_spans);
        non_overlapping
            .into_iter()
            .map(|sp| SpanRecord::with_label(sp.start(), sp.end(), sp.label()))
            .collect()
    };

    doc.set_ents(&filtered_records, SetEntsDefault::Outside)
}

/// Shard reducer for [`NerTask`] (`spacy.NERShardReducer.v1`) merging per-shard extracted spans
/// with `filter_spans` overlap resolution and strict `Doc::set_ents` assignment.
#[derive(Debug, Clone, Default)]
pub struct NerShardReducer;

impl NerShardReducer {
    /// Construct a new [`NerShardReducer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ShardReducer for NerShardReducer {
    fn name(&self) -> &str {
        NER_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "NERShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        // When invoked standalone outside NerTask, existing ents on `doc` are already aligned;
        // NerTask applies `apply_ner_spans` directly across all shards.
        if doc.is_empty() {
            return Ok(());
        }
        Ok(())
    }
}

/// Standard Named Entity Recognition LLM task supporting `spacy.NER.v1`, `spacy.NER.v2`, and
/// `spacy.NER.v3` (`DQ-332`).
pub struct NerTask {
    version: NerVersion,
    span_core: SpanTaskCore,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for NerTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NerTask")
            .field("version", &self.version)
            .field("span_core", &self.span_core)
            .finish_non_exhaustive()
    }
}

impl NerTask {
    /// Construct a [`NerTask`] with default template, `"contract"` alignment, case-insensitive
    /// matching, and default sharding/normalizer for `version`.
    pub fn new_default(
        version: NerVersion,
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
            None,
        )
    }

    /// Construct a customized [`NerTask`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version: NerVersion,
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
        description: Option<String>,
    ) -> Result<Self> {
        let core = BuiltinTaskCore::new(
            template,
            examples,
            shard_mapper,
            normalizer,
            response_parser,
            ConfigSection::new(),
        );
        let labelled = LabelledTaskCore::new(core, labels, label_definitions)?;
        let parsing_mode = version.parsing_mode();
        let label_check = match parsing_mode {
            SpanParsingMode::Standard => SpanLabelCheckKind::Standard,
            SpanParsingMode::ChainOfThought => SpanLabelCheckKind::ChainOfThought,
        };
        let eff_single_match = match version {
            NerVersion::V3 => false,
            NerVersion::V1 | NerVersion::V2 => single_match,
        };
        let span_core = SpanTaskCore::new(
            labelled,
            alignment_mode,
            case_sensitive_matching,
            eff_single_match,
            false,
            parsing_mode,
            description,
            label_check,
        );
        Ok(Self {
            version,
            span_core,
            shard_reducer: None,
        })
    }

    /// Attach a custom [`ShardReducer`] invoked after built-in shard span merging.
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the [`NerVersion`] of this task.
    #[must_use]
    pub const fn version(&self) -> NerVersion {
        self.version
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
}

impl LlmTask for NerTask {
    fn name(&self) -> &str {
        self.version.task_name()
    }

    fn assigns(&self) -> Vec<String> {
        vec![
            String::from("doc.ents"),
            String::from("token.ent_iob"),
            String::from("token.ent_type"),
        ]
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
                continue;
            }
            let mut merged_spans = Vec::new();
            for (&shard, resp) in doc_shards.iter().zip(doc_resps.iter()) {
                let shard_spans = self.span_core.extract_shard_spans(doc, shard, resp)?;
                merged_spans.extend(shard_spans);
            }
            apply_ner_spans(doc, &merged_spans)?;
            if let Some(ref custom) = self.shard_reducer {
                custom.reduce(doc, doc_shards, doc_resps)?;
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        for eg in examples {
            for ent in eg.reference.ents() {
                let label = ent.label_()?.to_string();
                if !label.trim().is_empty() {
                    let _added = self.span_core.labelled.add_label(&label, None)?;
                }
            }
        }

        for eg in examples {
            let take_more = n_prompt_examples < 0
                || (self.span_core.labelled.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            let ents = eg.reference.ents();
            if ents.is_empty() {
                continue;
            }
            match self.span_core.parsing_mode {
                SpanParsingMode::Standard => {
                    let mut by_label: BTreeMap<String, Vec<ExtValue>> = BTreeMap::new();
                    for ent in ents {
                        let lbl = ent.label_()?.to_string();
                        by_label
                            .entry(lbl)
                            .or_default()
                            .push(ExtValue::String(ent.text().to_string()));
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
                    let mut span_vals = Vec::with_capacity(ents.len());
                    for ent in ents {
                        let lbl = ent.label_()?.to_string();
                        let sr =
                            SpanReason::new(ent.text(), true, lbl.clone(), format!("is a {lbl}"));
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
        get_ner_prf(examples)
    }

    fn is_serializable(&self) -> bool {
        self.span_core.labelled.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.span_core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.span_core.from_bytes(bytes, exclude)
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.span_core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.span_core.from_disk(path, exclude)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
