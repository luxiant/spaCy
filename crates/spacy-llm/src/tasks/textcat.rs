//! Document text classification LLM task (`spacy.TextCat.v1`–`v3`,
//! `spacy.TextCatShardReducer.v1`) composing [`LabelledTaskCore`] and
//! `spacy_training::scorer::score_cats` (`DQ-334`, `DQ-335`, `DQ-340`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::scorer::{ScoreMap, score_cats};

use crate::diag::{debug_llm, warn_llm};
use crate::error::invalid_input_err;
use crate::normalizer::NormalizerKind;
use crate::tasks::builtin_task::{BuiltinTaskCore, LabelledTaskCore};
use crate::tasks::sharding::ShardMapperKind;
use crate::templates::{
    DEFAULT_TEXTCAT_TEMPLATE_V1, DEFAULT_TEXTCAT_TEMPLATE_V2, DEFAULT_TEXTCAT_TEMPLATE_V3,
    PromptTemplate, TemplateContext,
};
use crate::ty::{DocPrompts, FewShotExample, LlmTask, ShardReducer, ShardSpan, TaskResponseParser};

// DD:DQ-334 — Implement TextCatTask (spacy.TextCat.v1~v3) with binary auto-exclusive promotion, multi-class/multi-label parsing, safe 0.0 malformed recovery, and length-weighted TextCatShardReducer.v1.
// DD:DQ-340 — Connect TextCatTask::score to spacy_training::scorer::score_cats.

/// Canonical `@llm_tasks` identifier for `spacy.TextCat.v1`.
pub const TEXTCAT_TASK_V1: &str = "spacy.TextCat.v1";
/// Canonical `@llm_tasks` identifier for `spacy.TextCat.v2`.
pub const TEXTCAT_TASK_V2: &str = "spacy.TextCat.v2";
/// Canonical `@llm_tasks` identifier for `spacy.TextCat.v3`.
pub const TEXTCAT_TASK_V3: &str = "spacy.TextCat.v3";
/// Canonical `@llm_misc` identifier for [`TextCatShardReducer`].
pub const TEXTCAT_SHARD_REDUCER_NAME: &str = "spacy.TextCatShardReducer.v1";

/// Version variant of [`TextCatTask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextCatVersion {
    /// Zero/few-shot `spacy.TextCat.v1`.
    V1,
    /// Custom-template-aware `spacy.TextCat.v2`.
    V2,
    /// Label-definition-aware `spacy.TextCat.v3`.
    V3,
}

impl TextCatVersion {
    /// Return the canonical `@llm_tasks` registry identifier.
    #[must_use]
    pub const fn task_name(self) -> &'static str {
        match self {
            Self::V1 => TEXTCAT_TASK_V1,
            Self::V2 => TEXTCAT_TASK_V2,
            Self::V3 => TEXTCAT_TASK_V3,
        }
    }

    /// Return the default verbatim embedded `.jinja` template source for this version.
    #[must_use]
    pub const fn default_template(self) -> &'static str {
        match self {
            Self::V1 => DEFAULT_TEXTCAT_TEMPLATE_V1,
            Self::V2 => DEFAULT_TEXTCAT_TEMPLATE_V2,
            Self::V3 => DEFAULT_TEXTCAT_TEMPLATE_V3,
        }
    }
}

/// Token-length-weighted shard reducer for [`TextCatTask`] (`spacy.TextCatShardReducer.v1`).
#[derive(Debug, Clone, Default)]
pub struct TextCatShardReducer;

impl TextCatShardReducer {
    /// Construct a new [`TextCatShardReducer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Aggregate per-shard category score maps weighted by shard token length, falling back to
    /// uniform weights when all shards have zero length.
    #[must_use]
    pub fn aggregate_shard_cats(
        shards: &[ShardSpan],
        shard_cats: &[BTreeMap<String, f64>],
    ) -> BTreeMap<String, f64> {
        let mut combined: BTreeMap<String, f64> = BTreeMap::new();
        if shards.is_empty() || shard_cats.is_empty() {
            return combined;
        }
        let total_tokens: usize = shards.iter().map(|s| s.len()).sum();
        let n = shards.len().min(shard_cats.len());
        for i in 0..n {
            let weight = if total_tokens > 0 {
                shards[i].len() as f64 / total_tokens as f64
            } else {
                1.0 / n as f64
            };
            for (cat, &score) in &shard_cats[i] {
                let entry = combined.entry(cat.clone()).or_insert(0.0);
                *entry += score * weight;
            }
        }
        combined
    }
}

impl ShardReducer for TextCatShardReducer {
    fn name(&self) -> &str {
        TEXTCAT_SHARD_REDUCER_NAME
    }

    fn reduce(
        &self,
        _doc: &mut Doc,
        shards: &[ShardSpan],
        shard_responses: &[String],
    ) -> Result<()> {
        if shards.len() != shard_responses.len() {
            return Err(invalid_input_err(format!(
                "TextCatShardReducer shard count ({}) does not match response count ({})",
                shards.len(),
                shard_responses.len()
            )));
        }
        Ok(())
    }
}

/// Standard document text classification LLM task (`spacy.TextCat.v1`–`v3`) (`DQ-334`).
pub struct TextCatTask {
    version: TextCatVersion,
    labelled: LabelledTaskCore,
    exclusive_classes: bool,
    allow_none: bool,
    verbose: bool,
    shard_reducer: Option<Arc<dyn ShardReducer>>,
}

impl std::fmt::Debug for TextCatTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextCatTask")
            .field("version", &self.version)
            .field("exclusive_classes", &self.exclusive_classes)
            .field("allow_none", &self.allow_none)
            .field("verbose", &self.verbose)
            .field("labelled", &self.labelled)
            .finish_non_exhaustive()
    }
}

impl TextCatTask {
    /// Construct a [`TextCatTask`] with default template and upstream defaults
    /// (`exclusive_classes = false` unless single-label binary, `allow_none = true`,
    /// `verbose = false`).
    pub fn new_default(
        version: TextCatVersion,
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
            false,
            true,
            false,
        )
    }

    /// Construct a customized [`TextCatTask`].
    ///
    /// Automatically promotes `exclusive_classes` to `true` when configured with a single binary
    /// label, matching upstream `spacy-llm`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        version: TextCatVersion,
        template: PromptTemplate,
        labels: impl IntoIterator<Item = String>,
        label_definitions: BTreeMap<String, String>,
        examples: Vec<FewShotExample>,
        shard_mapper: ShardMapperKind,
        normalizer: NormalizerKind,
        response_parser: TaskResponseParser,
        exclusive_classes: bool,
        allow_none: bool,
        verbose: bool,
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
        let eff_exclusive = if labelled.labels().len() == 1 && !exclusive_classes {
            debug_llm(
                "textcat",
                "detected binary classification (single label): promoting exclusive_classes to true",
            );
            true
        } else {
            exclusive_classes
        };

        let mut this = Self {
            version,
            labelled,
            exclusive_classes: eff_exclusive,
            allow_none,
            verbose,
            shard_reducer: None,
        };
        this.sync_cfg();
        Ok(this)
    }

    /// Attach a custom [`ShardReducer`] invoked after built-in weighted shard aggregation.
    #[must_use]
    pub fn with_shard_reducer(mut self, reducer: Arc<dyn ShardReducer>) -> Self {
        self.shard_reducer = Some(reducer);
        self
    }

    /// Return the [`TextCatVersion`] of this task.
    #[must_use]
    pub const fn version(&self) -> TextCatVersion {
        self.version
    }

    /// Return `true` when operating in binary classification mode (exactly one label configured).
    #[must_use]
    pub fn use_binary(&self) -> bool {
        self.labelled.labels().len() == 1
    }

    /// Return whether classes are mutually exclusive.
    #[must_use]
    pub const fn exclusive_classes(&self) -> bool {
        self.exclusive_classes
    }

    /// Return whether `==NONE==` is permitted in non-exclusive classification.
    #[must_use]
    pub const fn allow_none(&self) -> bool {
        self.allow_none
    }

    /// Return whether verbose parsing diagnostics are enabled.
    #[must_use]
    pub const fn verbose(&self) -> bool {
        self.verbose
    }

    /// Borrow the underlying [`LabelledTaskCore`].
    #[must_use]
    pub fn labelled(&self) -> &LabelledTaskCore {
        &self.labelled
    }

    /// Mutably borrow the underlying [`LabelledTaskCore`].
    pub fn labelled_mut(&mut self) -> &mut LabelledTaskCore {
        &mut self.labelled
    }

    fn sync_cfg(&mut self) {
        self.labelled
            .core
            .cfg
            .insert("use_binary", ConfigValue::Bool(self.use_binary()));
        self.labelled.core.cfg.insert(
            "exclusive_classes",
            ConfigValue::Bool(self.exclusive_classes),
        );
        self.labelled
            .core
            .cfg
            .insert("allow_none", ConfigValue::Bool(self.allow_none));
        self.labelled
            .core
            .cfg
            .insert("verbose", ConfigValue::Bool(self.verbose));
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        self.labelled.sync_from_cfg()?;
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("exclusive_classes") {
            self.exclusive_classes = *v;
        }
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("allow_none") {
            self.allow_none = *v;
        }
        if let Some(ConfigValue::Bool(v)) = self.labelled.core.cfg.get("verbose") {
            self.verbose = *v;
        }
        if self.use_binary() {
            self.exclusive_classes = true;
        }
        Ok(())
    }

    fn parse_single_response(&self, response: &str) -> BTreeMap<String, f64> {
        let labels = self.labelled.labels();
        if labels.is_empty() {
            return BTreeMap::new();
        }
        let trimmed = response.trim();
        if self.use_binary() {
            let label = labels[0].clone();
            let upper = trimmed.to_ascii_uppercase();
            let score = if upper == "POS" {
                1.0
            } else if upper == "NEG" {
                0.0
            } else {
                warn_llm(
                    "textcat_parser",
                    &format!("unrecognized binary TextCat response '{trimmed}'; recording 0.0"),
                );
                0.0
            };
            let mut out = BTreeMap::new();
            out.insert(label, score);
            return out;
        }

        let mut categories: BTreeMap<String, f64> =
            labels.into_iter().map(|lbl| (lbl, 0.0)).collect();
        if trimmed.is_empty() {
            return categories;
        }
        if self.allow_none && trimmed == "==NONE==" {
            return categories;
        }

        let pred_parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if self.exclusive_classes && pred_parts.len() > 1 {
            warn_llm(
                "textcat_parser",
                &format!(
                    "LLM returned multiple labels ({}) for exclusive TextCat task; recording 0.0 for all labels",
                    pred_parts.join(", ")
                ),
            );
            return categories;
        }

        for part in pred_parts {
            if part.is_empty() {
                continue;
            }
            if let Some(canonical) = self.labelled.match_label(part) {
                categories.insert(canonical.to_string(), 1.0);
            } else {
                warn_llm(
                    "textcat_parser",
                    &format!("ignoring unrecognized TextCat label '{part}'; leaving score at 0.0"),
                );
            }
        }
        categories
    }
}

impl LlmTask for TextCatTask {
    fn name(&self) -> &str {
        self.version.task_name()
    }

    fn assigns(&self) -> Vec<String> {
        vec![String::from("doc.cats")]
    }

    fn prompt_template(&self) -> Option<&str> {
        Some(self.labelled.core.template.source())
    }

    fn cache_fingerprint(&self) -> String {
        self.labelled
            .core
            .cache_fingerprint(self.version.task_name())
    }

    fn labels(&self) -> Vec<String> {
        self.labelled.labels()
    }

    fn add_label(&mut self, label: &str, label_definition: Option<&str>) -> Result<usize> {
        let added = self.labelled.add_label(label, label_definition)?;
        if self.use_binary() {
            self.exclusive_classes = true;
        }
        self.sync_cfg();
        Ok(added)
    }

    fn generate_prompts(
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
        let exclusive = self.exclusive_classes;
        let allow_none = self.allow_none;

        self.labelled
            .core
            .generate_prompts_with_data(docs, context_length, move |_, _, _, _, _| {
                let mut ctx = TemplateContext::new();
                ctx.insert(String::from("labels"), labels_val.clone());
                ctx.insert(String::from("label_definitions"), defs_val.clone());
                ctx.insert(String::from("exclusive_classes"), ExtValue::Bool(exclusive));
                ctx.insert(String::from("allow_none"), ExtValue::Bool(allow_none));
                Ok(ctx)
            })
    }

    fn parse_responses(
        &self,
        docs: &mut [Doc],
        shards: &[Vec<ShardSpan>],
        responses: &[Vec<String>],
    ) -> Result<()> {
        let parsed = self
            .labelled
            .core
            .parse_and_validate_responses(docs, shards, responses)?;

        for ((doc, doc_shards), doc_resps) in docs.iter_mut().zip(shards.iter()).zip(parsed.iter())
        {
            if doc.is_empty() {
                continue;
            }
            let shard_cats: Vec<BTreeMap<String, f64>> = doc_resps
                .iter()
                .map(|resp| self.parse_single_response(resp))
                .collect();
            let aggregated = TextCatShardReducer::aggregate_shard_cats(doc_shards, &shard_cats);
            let cats_mut = doc.cats_mut();
            cats_mut.clear();
            for (k, v) in aggregated {
                cats_mut.insert(k, v);
            }
            if let Some(ref custom) = self.shard_reducer {
                custom.reduce(doc, doc_shards, doc_resps)?;
            }
        }
        Ok(())
    }

    fn initialize(&mut self, examples: &[Example], n_prompt_examples: isize) -> Result<()> {
        for eg in examples {
            for label in eg.reference.cats().keys() {
                if !label.trim().is_empty() {
                    let _added = self.labelled.add_label(label, None)?;
                }
            }
        }
        if self.use_binary() {
            self.exclusive_classes = true;
        }
        self.sync_cfg();

        let labels = self.labelled.labels();
        for eg in examples {
            let take_more = n_prompt_examples < 0
                || (self.labelled.core.examples.len() as isize) < n_prompt_examples;
            if !take_more {
                break;
            }
            let ref_cats = eg.reference.cats();
            if ref_cats.is_empty() {
                continue;
            }
            let answer = if self.use_binary() && !labels.is_empty() {
                let target = &labels[0];
                let score = ref_cats.get(target).copied().unwrap_or(0.0);
                if (score - 1.0).abs() < f64::EPSILON {
                    String::from("POS")
                } else {
                    String::from("NEG")
                }
            } else {
                let positives: Vec<&str> = ref_cats
                    .iter()
                    .filter(|&(_, &score)| (score - 1.0).abs() < f64::EPSILON)
                    .map(|(lbl, _)| lbl.as_str())
                    .collect();
                positives.join(",")
            };
            let fewshot = FewShotExample::new()
                .with_field("text", ExtValue::String(eg.reference.text().to_string()))
                .with_field("answer", ExtValue::String(answer));
            self.labelled.core.examples.push(fewshot);
        }
        Ok(())
    }

    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let labels = self.labelled.labels();
        score_cats(
            examples,
            "cats",
            &labels,
            !self.exclusive_classes,
            None,
            None,
        )
    }

    fn is_serializable(&self) -> bool {
        self.labelled.core.is_serializable()
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.labelled.core.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_bytes(bytes, exclude)?;
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.labelled.core.from_disk(path, exclude)?;
        self.sync_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
